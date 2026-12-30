"""Temporal E0 training, separate from the actor and dynamics optimizers."""

import copy
import torch
import torch.distributed as dist
from tensordict import TensorDict

from ..config import OptimizerCfg
from ..distributed import DDP_CAPTURE_WARMUP, distributed_objective, world_size
from ..learners.learner_utils import _capture_stream_and_pool, graph_state
from ..learners.pgmt_learner_utils import CapturedUpdate, build_optimizers, hidden_matrices, optimize
from .d0 import FrameReplay, VisualLearner
from .temporal import TemporalModel


class TemporalReplay(FrameReplay):
    """Reserve prefix slots in addition to the 32 eligible target exposures."""

    def __init__(self, n, cfg, device):
        super().__init__(n, cfg, device)
        self.prefix = cfg.prefix
        self.prop = (
            torch.zeros(cfg.frames, n, 5, 93, device=device, dtype=torch.half) if cfg.architecture != "t0" else None
        )

    def insert_exposure(self, ids, image, pose, terrain, tick, prop, reset):
        self.episode[ids] += reset.long()
        if self.prop is not None:
            self.prop[self.count[ids] % self.capacity, ids] = prop.half()
        super().insert(ids, image, pose, terrain, tick=tick)

    def sequence(self, ids, age, length, *, latest_only=True):
        count = self.count[ids]
        end = count - 1 - age
        pos = end[:, None] - torch.arange(length - 1, -1, -1, device=ids.device)
        idx = pos % self.capacity, ids[:, None]
        same = pos >= (count - self.capacity).clamp_min(0)[:, None]
        if latest_only:
            same = same & (self.episode_id[idx] == self.episode_id[end % self.capacity, ids, None])
        raw = torch.where(same[..., None, None], self.image[idx], 0)
        prop = (
            torch.where(same[..., None, None], self.prop[idx], 0)
            if self.prop is not None
            else raw.new_empty(*pos.shape, 0)
        )
        return raw, prop, same & (raw > 0).any((-1, -2)), pos

    def sample(self, ids, generator):
        count = self.count[ids]
        age = (torch.rand(ids.shape, device=ids.device, generator=generator) * (count - 7).clamp(1, 25)).long()
        raw, prop, valid, pos = self.sequence(ids, age, self.prefix + 8, latest_only=False)
        idx = pos[:, -8:] % self.capacity, ids[:, None]
        mask = self.mask[idx] & valid[:, -8:, None]
        return dict(
            image=raw,
            prop=prop,
            valid=valid,
            episode=torch.where(pos >= 0, self.episode_id[pos % self.capacity, ids[:, None]], -1),
            height=torch.where(mask, self.height[idx], 0).float(),
            mask=mask,
        )


class TemporalLearner(VisualLearner):
    def __init__(self, cfg, device, *, capture=False):
        self.cfg = cfg
        stream = _capture_stream_and_pool(torch.device(device))[0] if capture else None
        self.online = TemporalModel(cfg.architecture, depth_mode=cfg.depth_mode, blur=cfg.blur).to(device)
        self.opt = OptimizerCfg(kind="muon", lr=cfg.lr)
        enc = self.online.encoder
        matrices = [enc.cnn.projection[0].weight, *hidden_matrices(self.online.decoder)]
        if enc.fusion is not None:
            matrices.extend(hidden_matrices(enc.fusion))
        self.optimizer = build_optimizers(self.online, matrices, self.opt)
        self.reconstruct = distributed_objective(self.online, self._reconstruct, capture_stream=stream)
        self.target = copy.deepcopy(enc).eval().requires_grad_(False)
        self.target_decoder = copy.deepcopy(self.online.decoder).eval().requires_grad_(False)
        self.version = 0
        self.captured_step = None
        if capture:
            self.captured_step = CapturedUpdate(
                self._step,
                self._graph_state,
                DDP_CAPTURE_WARMUP if world_size() > 1 else 3,
            )
            self.captured_step.private_pool = True

    @property
    def active(self):
        return self.target if self.cfg.source == "ema" else self.online.encoder

    def _graph_state(self):
        return graph_state([self.online], list(self.optimizer.optimizers))

    def _reconstruct(self, image, prop, valid, episode, height, mask):
        # Burn-in is no-grad. Do not reuse detached autocast weights for supervised frames.
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=image.is_cuda and self.cfg.bf16,
            cache_enabled=False,
        ):
            prediction = self.online(image, prop, valid, episode)
        return torch.where(mask, prediction - height, 0).square().sum()

    def _step(self, data):
        loss = (
            self.reconstruct(*(data[k] for k in ("image", "prop", "valid", "episode", "height", "mask")))
            / data["count"]
        )
        norm = optimize(self.optimizer, loss, list(self.online.parameters()), self.opt)
        return {"stats": torch.stack((loss.detach(), norm))}

    def update(self, replay, eligible, generator):
        cfg = self.cfg
        ids = eligible[
            torch.randint(
                len(eligible),
                (cfg.updates, cfg.batch // 8),
                device=eligible.device,
                generator=generator,
            )
        ]
        batches = [replay.sample(index, generator) for index in ids]
        counts = torch.stack([b["mask"].sum() for b in batches]).float()
        if dist.is_initialized():
            dist.all_reduce(counts)
            counts /= dist.get_world_size()
        stats = []
        for data, count, ok in zip(batches, counts, (counts > 0).tolist(), strict=True):
            if not ok:
                continue
            data["count"] = count
            if self.captured_step is None:
                stats.append(self._step(data)["stats"])
            else:
                stats.append(self.captured_step(TensorDict(data, batch_size=[]))["stats"].clone())
        if not stats:
            return {"Depth/updates": 0.0}
        with torch.no_grad():
            decay = min(cfg.ema, (self.version + 1) / (self.version + 10))
            for target, src in (
                (self.target, self.online.encoder),
                (self.target_decoder, self.online.decoder),
            ):
                torch._foreach_lerp_(list(target.parameters()), list(src.parameters()), 1 - decay)
            self.version += 1
        mse, norm = torch.stack(stats).mean(0)
        return {
            "Depth/updates": float(len(stats)),
            "Depth/height_mse": mse,
            "Depth/grad": norm,
            "Depth/visual_graph": float(self.captured_step is not None and self.captured_step.captured),
            "Depth/version": float(self.version),
            "Depth/supervised_frames": counts.mean() / 187,
        }

    def state_dict(self):
        return dict(
            online=self.online.state_dict(),
            target=self.target.state_dict(),
            target_decoder=self.target_decoder.state_dict(),
            optimizer=self.optimizer.state_dict(),
            version=self.version,
        )

    def load_state_dict(self, data):
        super().load_state_dict(data)
        self.target_decoder.load_state_dict(data["target_decoder"])
