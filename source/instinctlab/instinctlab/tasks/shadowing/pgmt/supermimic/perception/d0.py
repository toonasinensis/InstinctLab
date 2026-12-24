"""Single-frame D0. Only the EMA encoder and the actor are needed on the robot."""

import copy
import torch
import torch.distributed as dist
from dataclasses import dataclass
from torch import nn
from torch.nn import functional as F

from ...models.restored_cnn import CnnActor
from ...tensor_math import yaw_angle
from ..config import OptimizerCfg
from ..distributed import distributed_objective
from ..learners.pgmt_learner_utils import build_optimizers, hidden_matrices, optimize
from .depth_latent import mlp
from .pgmt_perception import PGMTDepthEncoder


@dataclass(frozen=True)
class D0Config:
    variant: str
    frames: int = 48
    batch: int = 512
    updates: int = 10
    ema: float = 0.99
    lr: float = 0.0002
    latent_weight: float = 1.0
    chunk: int = 1024
    bf16: bool = True

    def __post_init__(self):
        if self.variant not in ("A50", "A10", "B50", "B10", "C10"):
            raise ValueError(self.variant)
        if min(self.frames, self.batch, self.updates, self.chunk, self.lr) <= 0 or not 0 <= self.ema < 1:
            raise ValueError("Invalid D0 training configuration")

    @property
    def period(self):
        return 5 if self.variant.endswith("10") else 1

    @property
    def mode(self):
        return self.variant[0]


class DepthInput(nn.Module):
    """Z16 with device scale in metres. Replay stores the bounded mm range in signed shorts."""

    def __init__(self):
        super().__init__()
        taps = torch.arange(-1, 2).float().square().mul(-0.5).softmax(0)
        self.register_buffer("kernel", torch.outer(taps, taps)[None, None])

    def forward(self, raw, scale=0.001):
        if raw.ndim != 3 or raw.shape[1:] != (48, 64):
            raise ValueError("Expected [N,48,64] optical depth")
        d = raw.float()[:, None] * scale
        d = torch.where((d > 0) & torch.isfinite(d), d.clamp_max(2.5), 2.5)
        blurred = F.conv2d(F.pad(d, (1,) * 4, mode="reflect"), self.kernel)
        return blurred * 0.4 - 0.5


class _DetachedLatent(nn.Module):
    def forward(self, z):
        if z.shape[-1] != 64:
            raise ValueError("D0 actor only accepts z64")
        return z.detach()


class D0Actor(CnnActor):
    def __init__(self, num_actions=29, **kwargs):
        super().__init__(num_actions, **kwargs)
        self.height_encoder = _DetachedLatent()

    def inputs(self, observation):
        if observation.shape[-1] != self.observation_width:
            raise ValueError("Invalid D0 actor observation")
        history, reference, packed = super().inputs(observation)
        return history, reference, packed[..., :64]


def actor_observation(physical, latent):
    # Reserve the original scan width for the shared physical normalizer. Erase every privileged value.
    return torch.cat((physical[..., :1678], F.pad(latent.detach().float(), (0, 123))), -1)


def local_geometry(terrain, state):
    return terrain.local(state[:, :3], yaw_angle(state[:, 3:7]))


def pose_input(state, heights):
    # Gravity in body axes (XYZW), joint angles and root-relative terrain. No global pose or motion ID.
    x, y, z, w = state[:, 3:7].unbind(-1)
    up = torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1)
    return torch.cat((up, state[:, 13:42], heights), -1)


class FrameReplay:
    """Per-environment ring, advanced only for new camera events, including real terminal frames."""

    def __init__(self, n, cfg, device):
        def storage(width, dtype):
            return torch.empty((cfg.frames, n, *width), dtype=dtype, device=device)

        self.image = storage((48, 64), torch.int16)
        self.height = storage((187,), torch.float16)
        self.mask = storage((187,), torch.bool)
        self.pose = storage((219,), torch.float16) if cfg.mode == "B" else None
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.episode = torch.zeros_like(self.count)
        self.episode_id = storage((), torch.long)
        self.control_step = storage((), torch.long)
        self.capacity = cfg.frames

    def insert(self, ids, image, state, terrain, *, tick=0, reset=False):
        heights, valid = local_geometry(terrain, state)
        mask = valid[:, None] & torch.isfinite(heights) & (image > 0).any((1, 2))[:, None]
        idx = self.count[ids] % self.capacity, ids
        if reset:
            self.episode[ids] += 1
        self.episode_id[idx] = self.episode[ids]
        self.control_step[idx] = tick
        self.image[idx] = image
        self.height[idx] = torch.where(mask, (-heights - 0.5).clamp(-1, 1), 0).half()
        self.mask[idx] = mask
        if self.pose is not None:
            self.pose[idx] = torch.where(mask.all(1, keepdim=True), pose_input(state, heights), 0).half()
        self.count[ids] += 1

    def window(self, ids, length):
        """Oldest first. Only the contiguous suffix of the current episode can be valid."""
        if not 1 <= length <= self.capacity:
            raise ValueError("Visual history exceeds the frame ring")
        index = self.count[ids, None] - torch.arange(length, 0, -1, device=ids.device)
        idx = index % self.capacity, ids[:, None]
        valid = (index >= 0) & (self.episode_id[idx] == self.episode[ids, None])
        return (
            torch.where(valid[..., None, None], self.image[idx], 0),
            torch.where(valid, self.control_step[idx], -1),
            valid,
        )

    def sample(self, ids, generator):
        count = self.count[ids]
        torch._assert_async((count > 0).all(), "Missing D0 reset image")
        age = (torch.rand(ids.shape, device=ids.device, generator=generator) * count.clamp_max(self.capacity)).long()
        idx = (count - age - 1) % self.capacity, ids
        return (
            self.image[idx],
            self.height[idx].float(),
            self.mask[idx],
            (self.pose[idx].float() if self.pose is not None else None),
        )


class Representation(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = PGMTDepthEncoder()
        self.decoder = mlp(64, (128, 256, 512), 187)


class VisualLearner:
    """Disjoint optimizer, DDP reducer and clipping for E0 and direct B. No policy gradients."""

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.pre = DepthInput().to(device)
        self.online = Representation().to(device)
        self.opt = OptimizerCfg(kind="muon", lr=cfg.lr)
        matrices = [self.online.encoder.projection[0].weight, *hidden_matrices(self.online.decoder)]
        self.optimizer = build_optimizers(self.online, matrices, self.opt)
        self.reconstruct = distributed_objective(self.online, self._reconstruct)
        self.target = copy.deepcopy(self.online.encoder).eval().requires_grad_(False)
        self.version = 0
        self.predictor = None
        if cfg.mode == "B":
            self.predictor = mlp(219, (512, 256), 64).to(device)
            self.direct = distributed_objective(self.predictor, self._direct)
            self.direct_optimizer = build_optimizers(self.predictor, hidden_matrices(self.predictor), self.opt)

    def amp(self, x):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda and self.cfg.bf16)

    @torch.no_grad()
    def encode(self, image):
        x = self.pre(image)
        with self.amp(x):
            return self.target(x).float()

    def _reconstruct(self, x, y, valid):
        with self.amp(x):
            prediction = self.online.decoder(self.online.encoder(x))
        return torch.where(valid, prediction.float() - y, 0).square().sum()

    def _direct(self, pose, target, valid):
        with self.amp(pose):
            prediction = self.predictor(pose)
        return torch.where(valid[:, None], prediction.float() - target, 0).square().mean(-1).sum()

    def update(self, replay, eligible, generator):
        cfg = self.cfg
        ids = eligible[
            torch.randint(len(eligible), (cfg.updates, cfg.batch), device=eligible.device, generator=generator)
        ]
        batches = [replay.sample(index, generator) for index in ids]
        counts = torch.stack([torch.stack((mask.sum(), mask.all(1).sum())) for _, _, mask, _ in batches]).float()
        if dist.is_initialized():
            dist.all_reduce(counts)
            counts /= dist.get_world_size()
        active = (counts > 0).tolist()
        stats = []
        for (image, height, valid, pose), count, (has_height, has_pose) in zip(batches, counts, active, strict=True):
            if not has_height:
                continue
            x = self.pre(image)
            loss = self.reconstruct(x, height, valid) / count[0]
            norm = optimize(self.optimizer, loss, list(self.online.parameters()), self.opt)
            b_loss = loss.new_zeros(())
            if self.predictor is not None and has_pose:
                with torch.no_grad(), self.amp(x):
                    z = self.target(x).float()
                b_loss = self.direct(pose, z, valid.all(1)) / count[1]
                optimize(self.direct_optimizer, b_loss, list(self.predictor.parameters()), self.opt)
            stats.append(torch.stack((loss.detach(), norm, b_loss.detach())))
        if not stats:
            return {"Depth/updates": 0.0}
        with torch.no_grad():
            decay = min(cfg.ema, (self.version + 1) / (self.version + 10))
            torch._foreach_lerp_(list(self.target.parameters()), list(self.online.encoder.parameters()), 1 - decay)
            self.version += 1
        mse, norm, direct = torch.stack(stats).mean(0)
        return {
            "Depth/updates": float(len(stats)),
            "Depth/height_mse": mse,
            "Depth/grad": norm,
            "Depth/direct_mse": direct,
            "Depth/version": float(self.version),
        }

    def state_dict(self):
        data = dict(
            online=self.online.state_dict(),
            target=self.target.state_dict(),
            optimizer=self.optimizer.state_dict(),
            version=self.version,
        )
        if self.predictor is not None:
            data.update(predictor=self.predictor.state_dict(), direct_optimizer=self.direct_optimizer.state_dict())
        return data

    def load_state_dict(self, data):
        for name in ("online", "target", "optimizer", "predictor", "direct_optimizer"):
            module = getattr(self, name, None)
            if module is not None:
                module.load_state_dict(data[name])
        self.version = int(data["version"])
