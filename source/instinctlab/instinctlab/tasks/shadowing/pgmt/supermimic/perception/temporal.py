"""Shared offline and online encoders for the C10-LN Height187 target."""

import torch
from torch import nn
from torch.nn import functional as F

from ...tensor_math import quat_apply_inverse
from .d0 import DepthInput, Representation
from .depth_latent import mlp

LAGS = {
    "t0": (0,),
    "t1": (0,),
    "t2": tuple(range(10)),
    "t3": (0, 1, 2, 5, 10, 20),
    "t4": (0, 1, 2, 5, 10, 20),
    "t5": (),
    "t6": (),
    "tmin": (0,),
    "tpose": (0,),
    "timg": (0, 1, 2, 5, 10, 20),
    "tprop": (0, 1, 2, 5, 10, 20),
}


class TemporalEncoder(nn.Module):
    """Per-exposure input is the last five noisy controller samples, oldest first."""

    def __init__(self, mode, cnn, *, depth_mode="v2", blur=True):
        super().__init__()
        self.cnn = cnn
        self.pre = DepthInput(depth_mode=depth_mode, blur=blur)
        self.mode = mode
        nprop = {"tmin": 32, "tpose": 6}.get(mode, 465)
        self.prop = mlp(nprop, (128,), 32) if mode not in ("t0", "t2", "t3", "t5") else None
        self.register_buffer("lags", torch.tensor(LAGS[mode], dtype=torch.long))
        width = 96 if self.prop else 64
        self.gru = nn.GRUCell(width, 64) if not LAGS[mode] else None
        self.fusion = mlp((width + 1) * len(LAGS[mode]), (256, 128), 64) if self.gru is None and mode != "t0" else None
        self.prefix = max(LAGS[mode], default=16)

    def features(self, raw, prop, *, blur_batch=0):
        b, t = raw.shape[:2]
        frames = raw.flatten(0, 1)
        # Each new BF16 blur batch size can stall cuDNN on first use. Only the
        # per-image filter sees padding. Preserve the CNN batch and its numerics.
        if len(frames) < blur_batch:
            frames = F.pad(frames, (0, 0, 0, 0, 0, blur_batch - len(frames)))
            image = self.pre(frames)[: b * t]
        else:
            image = self.pre(frames)
        z = self.cnn(image).view(b, t, 64)
        if self.prop is not None:
            p = prop.float()
            if self.mode in ("tmin", "tpose"):
                # G1 relative waist yaw, roll and pitch are joint indices 2, 5, 8.
                joints = p[:, :, -1, 6:35] if self.mode == "tmin" else p[:, :, -1, 8:15:3]
                p = torch.cat((p[:, :, -1, :3], joints), -1)
            z = torch.cat((z, self.prop(p.flatten(2))), -1)
        return z

    def recurrent(self, x, valid, h=None, reset=None):
        if h is None:
            h = x.new_zeros(len(x), 64)
        states = []
        for i, (u, ok) in enumerate(zip(x.unbind(1), valid.unbind(1), strict=True)):
            if reset is not None:
                h = torch.where(reset[:, i, None], 0, h)
            h = torch.where(ok[:, None], self.gru(u, h), h)
            states.append(h)
        return torch.stack(states, 1)

    def stack(self, x, valid, start=0, donor=None, episode=None):
        if self.fusion is None:
            return x[:, start:]
        times = torch.arange(start, x.shape[1], device=x.device)[:, None] - self.lags
        idx = times.clamp_min(0)
        mask = valid[:, idx] & (times >= 0)
        if episode is not None:
            mask = mask & (episode[:, idx] == episode[:, start:, None])
        values = x[:, idx]
        if donor is not None:
            # Only image features change. Keep the recipient's proprioception and current image.
            past = self.lags[None, None, :, None] > 0
            image = torch.where(past, donor[:, idx, :64], values[..., :64])
            values = torch.cat((image, values[..., 64:]), -1)
        if self.mode in ("timg", "tprop"):
            # Equal fusion network. Only suppress the indicated modality in history.
            past = self.lags[None, None, :, None] > 0
            a, b = values.split((64, 32), -1)
            values = torch.cat(
                (
                    a.masked_fill(past, 0) if self.mode == "tprop" else a,
                    b.masked_fill(past, 0) if self.mode == "timg" else b,
                ),
                -1,
            )
        inputs = torch.cat((values * mask[..., None], mask[..., None].float()), -1)
        return F.layer_norm(self.fusion(inputs.flatten(2)).float(), (64,))

    def forward(self, raw, prop, valid, episode=None):
        if self.gru is None:
            return self.stack(self.features(raw, prop), valid, self.prefix, episode=episode)
        # Negative time is padding. A genuine first frame can be supervised immediately.
        n = self.prefix
        reset = None if episode is None else episode[:, n:] != episode[:, n - 1 : -1]
        warm_valid = valid[:, :n]
        if episode is not None:
            # Only the last warm episode can reach the first supervised exposure.
            warm_valid = warm_valid & (episode[:, :n] == episode[:, n - 1 : n])
        with torch.no_grad():
            warm = self.features(raw[:, :n], prop[:, :n])
            h = self.recurrent(warm, warm_valid)[:, -1]
        x = self.features(raw[:, n:], prop[:, n:])
        return F.layer_norm(self.recurrent(x, valid[:, n:], h, reset).float(), (64,))


class TemporalModel(nn.Module):
    def __init__(self, mode, *, depth_mode="v2", blur=True):
        super().__init__()
        base = Representation(ln=True)
        self.encoder = TemporalEncoder(mode, base.encoder, depth_mode=depth_mode, blur=blur)
        self.decoder = base.decoder

    def forward(self, raw, prop, valid, episode=None):
        return self.decoder(self.encoder(raw, prop, valid, episode)).float()


def visibility(xyz, camera, depth, robot, intrinsics, tolerance=0.05):
    """Reproject each current world point into the past 21 real exposures, including t."""
    fx, fy = intrinsics
    seen = torch.zeros_like(xyz[..., 0], dtype=torch.bool)
    for lag in range(min(21, depth.shape[1])):
        length = depth.shape[1] - lag
        pose = camera[:, :length, None]
        points = quat_apply_inverse(pose[..., 3:], xyz[:, lag:] - pose[..., :3])
        z = -points[..., 2]
        u = (23.5 + fx * points[..., 0] / z.clamp_min(1e-5)).round().long()
        v = (15.5 - fy * points[..., 1] / z.clamp_min(1e-5)).round().long()
        ok = (z > 0) & (z <= 2.5) & (u >= 0) & (u < 48) & (v >= 0) & (v < 32)
        ix = (48 * v + u).clamp(0, 1535)
        mm = depth[:, :length].flatten(2).gather(2, ix)
        ok &= (mm > 0) & ~robot[:, :length].flatten(2).gather(2, ix)
        ok &= (mm.float() * 0.001 - z).abs() <= tolerance
        if lag == 0:
            current = ok
        seen[:, lag:] |= ok
    return current, seen & ~current, ~seen


def step_edge(xyz):
    z = xyz[..., 2].reshape(*xyz.shape[:2], 17, 11)
    edge = torch.zeros_like(z, dtype=torch.bool)
    for dim in (-1, -2):
        jump = z.diff(dim=dim).abs() >= 0.06
        edge.narrow(dim, 0, jump.size(dim)).logical_or_(jump)
        edge.narrow(dim, 1, jump.size(dim)).logical_or_(jump)
    return edge.flatten(2)
