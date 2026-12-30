"""10 Hz temporal observation state shared by collection, imagination and deployment."""

import torch
from dataclasses import dataclass
from torch.nn import functional as F

from ...models.cross_attention import unpack_terms
from .d0 import D0Config
from .d0_inference import D0Inference
from .temporal import LAGS, TemporalModel


@dataclass(frozen=True)
class TemporalConfig(D0Config):
    architecture: str = "t1"
    source: str = "ema"
    frames: int = 52
    depth_mode: str = "v2"  # Released checkpoints omit this field. New HOI jobs explicitly select near.
    hoi: str = "disabled"

    @property
    def blur(self):
        return self.hoi == "disabled"

    def __post_init__(self):
        super().__post_init__()
        if self.hoi != "disabled":
            from .hoi_depth import MASK_RATE

            if self.hoi not in MASK_RATE or (self.depth_mode, self.architecture, self.source) != (
                "near",
                "t6",
                "online",
            ):
                raise ValueError("HOI requires a known arm with near and T6-Online")
        if self.depth_mode not in ("near", "v2"):
            raise ValueError(f"Unknown temporal depth mode: {self.depth_mode}")
        if self.variant != "C10LN" or self.architecture not in (
            "t0",
            "t1",
            "tmin",
            "tpose",
            "t4",
            "t6",
        ):
            raise ValueError("Temporal base requires a supported C10-LN architecture")
        if self.source not in ("online", "ema") or self.frames < 32 + self.prefix or self.batch % 8:
            raise ValueError("Invalid source, history capacity or supervision batch")

    @property
    def prefix(self):
        return max(LAGS[self.architecture], default=16)


def empty_memory(cfg, n, device):
    if cfg.architecture == "t4":
        # At the next exposure these are the 20 preceding feature/validity pairs.
        return torch.zeros(n, 20, 97, device=device, dtype=torch.half)
    return torch.zeros(n, 64 if cfg.architecture == "t6" else 0, device=device, dtype=torch.half)


@torch.no_grad()
def advance(cfg, encoder, image, prop, old, held, *, blur_batch=0):
    """Only actual exposures call this function. Missing images advance time but hold z."""
    ok = (image > 0).any((1, 2))
    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=image.is_cuda and cfg.bf16,
        cache_enabled=False,
    ):
        x = encoder.features(image[:, None], prop[:, None].detach().half(), blur_batch=blur_batch)[:, 0]
        if cfg.architecture == "t4":
            row = torch.cat((x, ok[:, None]), -1).half()
            history = torch.cat((old, row[:, None]), 1)
            z = encoder.stack(history[:, :, :96].float(), history[:, :, 96].bool(), 20)[:, 0]
            new = history[:, 1:]
        elif cfg.architecture == "t6":
            h = encoder.gru(x, old.float()).half()
            new = torch.where(ok[:, None], h, old)
            z = F.layer_norm(new.float(), (64,))
        else:
            z = encoder.stack(x[:, None], ok[:, None])[:, 0]
            new = old
    return torch.where(ok[:, None], z.half(), held), new


class TemporalInference(D0Inference):
    """External cameras pass only newly exposed rows to expose(), then act() at control rate."""

    def reset(self, ids=None):
        if self.held is None:
            return
        if ids is None:
            ids = slice(None)
        self.held[ids] = 0
        self.memory[ids] = 0
        self.ready[ids] = False

    @torch.inference_mode(False)
    def initialize(self, n, device):
        self.held = torch.zeros(n, 64, device=device, dtype=torch.half)
        self.memory = empty_memory(self.cfg, n, device)
        self.ready = torch.zeros(n, device=device, dtype=torch.bool)

    @torch.no_grad()
    def expose(self, raw, history, ids=None, scale=0.001):
        if history.ndim != 2 or history.shape[-1] < 930 or len(raw) != len(history):
            raise ValueError("Expected one packed physical history per exposure")
        if scale <= 0:
            raise ValueError("Positive depth scale required")
        if ids is None:
            if self.held is not None and len(self.held) != len(raw):
                raise ValueError("Call initialize before changing the batch size")
            if self.held is None:
                self.initialize(len(raw), raw.device)
            ids = torch.arange(len(raw), device=raw.device)
        elif self.held is None or len(ids) != len(raw):
            raise ValueError("Initialize the complete batch before exposing selected rows")
        if raw.shape[1:] == (36, 64):
            raw = raw[:, 2:-2, 8:-8]
        if raw.dtype != torch.int16 or scale != 0.001:
            mm = raw.float() * (1000 * scale)
            if self.cfg.depth_mode == "near":
                mm = torch.nan_to_num(mm, nan=0.0, posinf=2500.0, neginf=0.0)
            raw = torch.where(torch.isfinite(mm), mm.clamp(0, 2500).round(), 0).short()
        prop = unpack_terms(history[:, :930], (3, 3, 29, 29, 29), 10)[:, -5:]
        self.held[ids], self.memory[ids] = advance(self.cfg, self.encoder, raw, prop, self.memory[ids], self.held[ids])
        self.ready[ids] = True
        return self.held.float()

    def encode(self, *args, **kwargs):
        raise RuntimeError("Use expose(raw, history) at 10 Hz and act(history_reference, z) at 50 Hz")

    @torch.no_grad()
    def collect(self, observation):
        if self.native is None:
            raise ValueError("External cameras must call expose and act explicitly")
        if self.held is None:
            self.initialize(len(observation), observation.device)
        step = self.native.episode_length_buf
        self.reset((step == 0).nonzero().flatten())
        ids = ((step % self.cfg.period == 0) | ~self.ready).nonzero().flatten()
        c = self.native.command_manager.get_term("motion")
        for group in ids.split(self.cfg.chunk):
            if len(group):
                pose = torch.cat(
                    (
                        c.robot_anchor_pos_w[group],
                        c.robot_anchor_quat_w[group],
                        observation.new_zeros(len(group), 6),
                        c.robot_joint_pos[group],
                    ),
                    -1,
                )
                self.expose(self.renderer(pose), observation[group], group)
        return self.act(observation[:, :1678], self.held)

    @classmethod
    def load(cls, policy, saved, device, native, weights):
        cfg = TemporalConfig(**saved["supermimic"]["contract"]["depth"])
        model = TemporalModel(cfg.architecture, depth_mode=cfg.depth_mode, blur=cfg.blur)
        encoder = model.encoder.to(device).eval().requires_grad_(False)
        if weights == "online":
            state = {
                k.removeprefix("encoder."): v for k, v in saved["depth"]["online"].items() if k.startswith("encoder.")
            }
        else:
            state = saved["depth"]["target"]
        encoder.load_state_dict(state, strict=True)
        renderer = None
        if native is not None:
            from .d0_camera import DepthRenderer

            c = native.command_manager.get_term("motion")
            renderer = DepthRenderer(
                c.reference.cfg.robot_model_path,
                c.robot.joint_names,
                c.terrain.mesh,
                device,
                depth_mode=cfg.depth_mode,
                exclude_mount=cfg.hoi != "disabled",
            )
        return cls(policy, encoder, cfg, native, renderer).eval()


class FeatureJournal:
    """One row per exposure. Capacity also covers resets on every control step."""

    def __init__(self, steps, n, device):
        self.rows = torch.zeros(steps + 20, n, 97, device=device, dtype=torch.half)

    def write(self, ids, count, feature):
        self.rows[(count - 1) % len(self.rows), ids] = feature

    def read(self, ids, count, step):
        lag = torch.arange(19, -1, -1, device=ids.device)
        index = count[:, None] - 1 - lag
        valid = (index >= 0) & (lag * 5 <= step[:, None])
        return torch.where(valid[..., None], self.rows[index % len(self.rows), ids[:, None]], 0)
