"""Single-frame D0. Only the EMA encoder and the actor are needed on the robot."""

import copy
import torch
import torch.distributed as dist
from dataclasses import dataclass
from tensordict import TensorDict
from torch import nn
from torch.nn import functional as F

from ...models.restored_cnn import CnnActor
from ...tensor_math import yaw_angle
from ..config import OptimizerCfg
from ..distributed import DDP_CAPTURE_WARMUP, distributed_objective, world_size
from ..learners.learner_utils import _capture_stream_and_pool, graph_state
from ..learners.pgmt_learner_utils import CapturedUpdate, build_optimizers, hidden_matrices, optimize
from .depth_latent import mlp
from .pgmt_perception import PGMTDepthEncoder


@dataclass(frozen=True)
class D0Config:
    variant: str
    frames: int = 32
    max_latent_age: int | None = 100
    batch: int = 512
    updates: int = 10
    ema: float = 0.99
    lr: float = 0.0002
    latent_weight: float = 1.0
    chunk: int = 1024
    bf16: bool = True

    def __post_init__(self):
        if self.variant not in ("A50", "A10", "B50", "B10", "C10", "D10", "B10LN", "C10LN", "D10LN", "J10LN"):
            raise ValueError(self.variant)
        if (
            (self.max_latent_age is not None and self.max_latent_age < 0)
            or min(self.frames, self.batch, self.updates, self.chunk, self.lr) <= 0
            or not 0 <= self.ema < 1
        ):
            raise ValueError("Invalid D0 training configuration")

    @property
    def period(self):
        return 5 if self.variant.removesuffix("LN").endswith("10") else 1

    @property
    def mode(self):
        # J uses exactly the same policy-gradient raycast path as D.
        return "D" if self.joint_reconstruction else self.variant[0]

    @property
    def joint_reconstruction(self):
        return self.variant == "J10LN"

    @property
    def ln(self):
        return self.variant.endswith("LN")


class DepthInput(nn.Module):
    """Z16 with device scale in metres. Replay stores the bounded mm range in signed shorts."""

    def __init__(self, legacy=False, *, depth_mode="v2", blur=True):
        super().__init__()
        self.legacy = legacy
        self.depth_mode = depth_mode
        self.blur = blur
        taps = torch.arange(-1, 2).float().square().mul(-0.5).softmax(0)
        self.register_buffer("kernel", torch.outer(taps, taps)[None, None])

    def forward(self, raw, scale=0.001):
        if not self.legacy and raw.ndim == 3 and raw.shape[1:] == (36, 64):
            raw = raw[:, 2:-2, 8:-8]
        shape = (48, 64) if self.legacy else (32, 48)
        if raw.ndim != 3 or raw.shape[1:] != shape:
            raise ValueError(f"Expected [N,{shape[0]},{shape[1]}] optical depth")
        d = raw.float()[:, None] * scale
        if self.depth_mode == "near":
            # Local holes map to near. Temporal validity is checked on the unfilled frame.
            d = torch.nan_to_num(d, nan=0.1).clamp(0.1, 2.5)
        else:
            d = torch.where((d > 0) & torch.isfinite(d), d.clamp_max(2.5), 2.5)
        if self.blur:
            d = F.conv2d(F.pad(d, (1,) * 4, mode="reflect"), self.kernel)
        return d * 0.4 - 0.5


class _DetachedLatent(nn.Module):
    def __init__(self, legacy=False):
        super().__init__()
        self.register_buffer("mean", torch.zeros(64), persistent=not legacy)
        self.register_buffer("std", torch.ones(64), persistent=not legacy)
        self.register_buffer("initialized", torch.tensor(False), persistent=not legacy)

    @torch.no_grad()
    def update(self, sums):
        # Reduce the count too. A rank with no valid observations must participate.
        if dist.is_initialized():
            dist.all_reduce(sums)
        count = sums[-1]
        mean = sums[:64] / count.clamp_min(1)
        var = (sums[64:128] / count.clamp_min(1) - mean.square()).clamp_min(0)
        rate = torch.where(self.initialized, 0.01, 1.0) * (count > 0)
        var = torch.lerp(self.std.square(), var, rate) + rate * (1 - rate) * (mean - self.mean).square()
        self.mean.lerp_(mean, rate)
        self.std.copy_(var.clamp_min(1e-4).sqrt())
        self.initialized.logical_or_(count > 0)
        sums.zero_()

    def forward(self, z):
        if z.shape[-1] != 64:
            raise ValueError("D0 actor only accepts z64")
        return (z.detach() - self.mean) / self.std


class D0Actor(CnnActor):
    def __init__(self, num_actions=29, legacy=False, **kwargs):
        super().__init__(num_actions, **kwargs)
        self.height_encoder = _DetachedLatent(legacy)

    def inputs(self, observation):
        if observation.shape[-1] != self.observation_width:
            raise ValueError("Invalid D0 actor observation")
        history, reference, packed = super().inputs(observation)
        return history, reference, packed[..., :64]


class _PolicyLatent(_DetachedLatent):
    def forward(self, z):
        return (z - self.mean) / self.std


class D10Actor(D0Actor):
    """The actor owns the only depth CNN, including in optimizer, DDP and EMA snapshots."""

    def __init__(self, num_actions=29, **kwargs):
        super().__init__(num_actions, **kwargs)
        self.height_encoder = _PolicyLatent()
        self.encoder = PGMTDepthEncoder()


class NormalizedEncoder(PGMTDepthEncoder):
    def forward(self, depth):
        return F.layer_norm(super().forward(depth).float(), (64,))


class LNActor(D0Actor):
    """Visual features arrive normalized. B and C do not update the encoder from policy."""

    def __init__(self, num_actions=29, **kwargs):
        super().__init__(num_actions, **kwargs)
        self.height_encoder = nn.Identity()


class PolicyLNActor(LNActor):
    split_encoder = True
    joint_reconstruction = False

    def __init__(self, num_actions=29, **kwargs):
        super().__init__(num_actions, **kwargs)
        # Match the independent E0 stream without changing reset or policy RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() + 71527)
            self.encoder = NormalizedEncoder()


class JointLNActor(PolicyLNActor):
    joint_reconstruction = True


class PolicyVision:
    """Raycast has no state derivative. Only the policy loss trains the CNN."""

    def __init__(self, actor, cfg, device):
        self.cfg = cfg
        self.pre = DepthInput().to(device)
        self.encoder = actor.encoder

    def encode(self, image):
        x = self.pre(image.detach())
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg.bf16 and x.is_cuda):
            return self.encoder(x).float()


def actor_observation(physical, latent, *, policy_gradient=False):
    # Reserve the original scan width for the shared physical normalizer. Erase every privileged value.
    z = latent if policy_gradient else latent.detach()
    return torch.cat((physical[..., :1678], F.pad(z.float(), (0, 123))), -1)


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

        self.image = storage((32, 48), torch.int16)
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
    def __init__(self, ln=False):
        super().__init__()
        self.encoder = NormalizedEncoder() if ln else PGMTDepthEncoder()
        self.decoder = mlp(64, (128, 256, 512), 187)


class VisualLearner:
    """Disjoint optimizer, DDP reducer and clipping for E0 and direct B. No policy gradients."""

    def __init__(self, cfg, device, *, capture=False):
        self.cfg = cfg
        stream = _capture_stream_and_pool(torch.device(device))[0] if capture else None
        self.pre = DepthInput().to(device)
        self.online = Representation(cfg.ln).to(device)
        self.opt = OptimizerCfg(kind="muon", lr=cfg.lr)
        matrices = [self.online.encoder.projection[0].weight, *hidden_matrices(self.online.decoder)]
        self.optimizer = build_optimizers(self.online, matrices, self.opt)
        self.reconstruct = distributed_objective(self.online, self._reconstruct, capture_stream=stream)
        self.target = copy.deepcopy(self.online.encoder).eval().requires_grad_(False)
        self.version = 0
        self.predictor = None
        if cfg.mode == "B":
            self.predictor = mlp(219, (512, 256), 64).to(device)
            if cfg.ln:
                self.predictor.append(nn.LayerNorm(64, elementwise_affine=False))
            self.direct = distributed_objective(self.predictor, self._direct, capture_stream=stream)
            self.direct_optimizer = build_optimizers(self.predictor, hidden_matrices(self.predictor), self.opt)

        self.captured_step = None
        if capture:
            self.captured_step = CapturedUpdate(
                self._step, self._graph_state, DDP_CAPTURE_WARMUP if world_size() > 1 else 3
            )
            # This graph can run 0..N times before WM. It cannot share its pool with the ordered WM/actor/critic graphs.
            self.captured_step.private_pool = True

    def _graph_state(self):
        modules = [self.online, self.target, self.pre]
        optimizers = list(self.optimizer.optimizers)
        if self.predictor is not None:
            modules.append(self.predictor)
            optimizers.extend(self.direct_optimizer.optimizers)
        return graph_state(modules, optimizers)

    def reset_graph(self):
        if self.captured_step is not None:
            self.captured_step.reset()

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

    def _step(self, data):
        x, valid, count = self.pre(data["image"]), data["valid"], data["count"]
        loss = self.reconstruct(x, data["height"], valid) / count[0]
        norm = optimize(self.optimizer, loss, list(self.online.parameters()), self.opt)
        b_loss = loss.new_zeros(())
        if self.predictor is not None and "pose" in data:
            with torch.no_grad(), self.amp(x):
                z = self.target(x).float()
            b_loss = self.direct(data["pose"], z, valid.all(1)) / count[1]
            optimize(self.direct_optimizer, b_loss, list(self.predictor.parameters()), self.opt)
        return {"stats": torch.stack((loss.detach(), norm, b_loss.detach()))}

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
            data = dict(image=image, height=height, valid=valid, count=count)
            if self.predictor is not None and has_pose:
                data["pose"] = pose
            if self.captured_step is None or (self.predictor is not None and not has_pose):
                stats.append(self._step(data)["stats"])
            else:
                stats.append(self.captured_step(TensorDict(data, batch_size=[]))["stats"].clone())
        if not stats:
            return {"Depth/updates": 0.0}
        with torch.no_grad():
            decay = min(cfg.ema, (self.version + 1) / (self.version + 10))
            torch._foreach_lerp_(list(self.target.parameters()), list(self.online.encoder.parameters()), 1 - decay)
            self.version += 1
        mse, norm, direct = torch.stack(stats).mean(0)
        return {
            "Depth/updates": float(len(stats)),
            "Depth/visual_graph": float(self.captured_step is not None and self.captured_step.captured),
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
        self.reset_graph()
        for name in ("online", "target", "optimizer", "predictor", "direct_optimizer"):
            module = getattr(self, name, None)
            if module is not None:
                module.load_state_dict(data[name])
        self.version = int(data["version"])


class JointReconstruction:
    """Evaluate E0 on the current policy CNN without invoking its DDP hooks twice.

    A stateless copy carries only this iteration's gradients. The optimizer for
    the shared encoder is owned exclusively by the actor learner.
    """

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.net = Representation(ln=True).to(device)
        self.pre = DepthInput().to(device)
        self.opt = OptimizerCfg(kind="muon", lr=cfg.lr)
        decoder = self.net.decoder
        self.optimizer = build_optimizers(decoder, hidden_matrices(decoder), self.opt)
        if dist.is_initialized():
            for p in decoder.parameters():
                dist.broadcast(p.detach(), 0)

    @torch.enable_grad()
    def prepare(self, learner, replay, eligible, generator):
        self.net.encoder.load_state_dict(learner.policy.network.encoder.state_dict())
        self.net.zero_grad(set_to_none=True)
        cfg = self.cfg
        ids = eligible[
            torch.randint(len(eligible), (cfg.updates, cfg.batch), device=eligible.device, generator=generator)
        ]
        totals = torch.zeros(2, device=eligible.device)
        for rows in ids:
            image, height, mask, _ = replay.sample(rows, generator)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16 and image.is_cuda):
                out = self.net.decoder(self.net.encoder(self.pre(image)))
            loss = torch.where(mask, out.float() - height, 0).square().sum()
            loss.backward()
            totals[0].add_(loss.detach())
            totals[1].add_(mask.sum())
        grads = [p.grad for p in self.net.parameters()]
        flat = torch.cat([v.flatten() for v in grads])
        if dist.is_initialized():
            dist.all_reduce(totals)
            dist.all_reduce(flat)
        # Sum over all valid height cells on all ranks. One combined encoder
        # update per actor step, irrespective of the number of replay batches.
        den = totals[1].clamp_min(1)
        flat.div_(den)
        torch._assert_async(torch.isfinite(flat).all(), "Invalid J10 reconstruction gradient")
        for dst, src in zip(grads, flat.split([v.numel() for v in grads]), strict=True):
            dst.copy_(src.view_as(dst))
        for dst, src in zip(learner.aux_grad, self.net.encoder.parameters(), strict=True):
            dst.copy_(src.grad)
        norm = torch.stack([v.square().sum() for v in learner.aux_grad]).sum().sqrt()
        if totals[1].item() > 0:
            torch.nn.utils.clip_grad_norm_(self.net.decoder.parameters(), self.opt.max_grad_norm)
            self.optimizer.step()
        return {
            "Depth/height_mse": totals[0] / den,
            "Depth/aux_gradient_norm": norm,
            "Depth/aux_valid_cells": totals[1],
            "Depth/aux_batches": float(cfg.updates),
        }

    def state_dict(self):
        return {"decoder": self.net.decoder.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state):
        self.net.decoder.load_state_dict(state["decoder"])
        self.optimizer.load_state_dict(state["optimizer"])
