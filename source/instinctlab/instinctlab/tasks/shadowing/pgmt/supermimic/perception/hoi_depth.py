"""Training-only HOI depth randomization. A replay row owns its episode key and curriculum step."""

import math
import numpy as np
import torch
from functools import lru_cache

import warp as wp

START = 50_000
RAMP = 2_000
MASK_RATE = {"r0": 0.0, "r0-n": 0.0, "r1": 0.4, "r1-lite": 0.2, "r1-cl": 0.4, "r1-ada": 0.4}
TEMPLATES = 1024


@lru_cache(maxsize=1)
def mask_ranks():
    """Order all 1536 pixels by distance to a union. Thresholding gives exact in-frame area.

    Three adjacent positions of the same shape allow slight motion without wrapping at borders.
    The bank is shared across runs, independent of any evaluation object or training RNG.
    """
    rng = np.random.default_rng(3105)
    y, x = np.indices((32, 48))
    bank = np.empty((TEMPLATES, 3, 1536), dtype=np.int16)
    for i in range(TEMPLATES):
        score = np.full((3, 32, 48), np.inf)
        direction = rng.uniform(0, 2 * np.pi)
        shift = np.arange(-1, 2)[:, None, None]
        for _ in range(rng.integers(1, 3)):
            kind = rng.integers(4)
            angle = rng.uniform(0, np.pi)
            c, s = np.cos(angle), np.sin(angle)
            dx = x - rng.uniform(0, 47) - shift * np.cos(direction)
            dy = y - rng.uniform(0, 31) - shift * np.sin(direction)
            ratio = rng.uniform(3, 6) if kind == 2 else rng.uniform(0.65, 1.8)
            u, v = (c * dx + s * dy) / ratio, -s * dx + c * dy
            if kind in (0, 2):
                distance = np.maximum(np.abs(u), np.abs(v))
            else:
                distance = np.hypot(u, v)
                if kind == 3:
                    distance *= 1 + 0.23 * np.sin(3 * np.arctan2(v, u)) + 0.12 * np.cos(u * 0.5)
            score = np.minimum(score, distance * math.sqrt(ratio))
        order = score.reshape(3, -1).argsort(axis=1)
        np.put_along_axis(bank[i], order, np.arange(1536, dtype=np.int16)[None], axis=1)
    return bank


# Per-exposure columns 0:3 xyz, 3:6 rpy, 6:8 relative focal corrections, 8:10
# principal offsets, 10:12 bias/std, 12 scratch control flag, 13:17 template/phase/area/z, 17 duration class.
@wp.kernel
def _parameters(
    episode: wp.array2d(dtype=int),
    frame: wp.array(dtype=int),
    seed: int,
    mask_rate: float,
    adaptive: int,
    out: wp.array2d(dtype=float),
    noise_key: wp.array(dtype=int),
):
    i = wp.tid()
    # Seeding by physical env and reset tick makes row order, batch size and replay age irrelevant.
    root = wp.rand_init(seed, episode[i, 0])
    episode_key = wp.rand_init(wp.randi(root), episode[i, 1])
    key = wp.randi(episode_key)
    pixel = wp.rand_init(key, frame[i])
    noise_key[i] = wp.randi(pixel)
    code = episode[i, 2]
    alpha = float(code) / float(RAMP)
    p = mask_rate * alpha
    cap = int(691)
    if code < 0:
        # Scratch schedules are frozen at reset. No extra replay column or graph input.
        packed = -code - 1
        alpha = float(packed % 8192) / 5000.0
        spec = packed // 8192
        p = float(spec % 512) / 1000.0
        cap = (spec // 512) * 1536 // 100
        # Only the optional Ada arm needs an entire control cohort.
        if adaptive == 1:
            control_key = wp.rand_init(key, 73561)
            if wp.randf(control_key) < 0.2:
                out[i, 12] = 1.0
                p = 0.0
            else:
                p = p / 0.8
    elif alpha <= 0.0:
        return
    # Separate stream for the mask even on otherwise clean frames.
    mask_key = wp.rand_init(key, 17451)
    if alpha > 0.0 and wp.randf(episode_key) < 0.8:
        for j in range(3):
            out[i, j] = wp.randf(episode_key, -0.02, 0.02) * alpha
            degrees = 2.0 if j == 1 else 1.0
            out[i, 3 + j] = wp.randf(episode_key, -1.0, 1.0) * degrees * 0.01745329252 * alpha
        out[i, 6] = wp.randf(episode_key, -0.05, 0.05) * alpha
        out[i, 7] = wp.randf(episode_key, -0.05, 0.05) * alpha
        out[i, 8] = wp.randf(episode_key, -0.63, 0.63) * alpha
        out[i, 9] = wp.randf(episode_key, -0.35, 0.35) * alpha
        bias_std = wp.randf(episode_key, 5.0, 25.0)
        out[i, 10] = wp.randn(episode_key) * bias_std * alpha
        out[i, 11] = wp.randf(episode_key, 10.0, 50.0) * alpha

    if p <= 0.0:
        return
    whole = 0.4 * p
    segment = int(0)
    age = int(frame[i])
    kind = float(3.0)
    event_seed = wp.randi(mask_key)
    if wp.randf(mask_key) >= whole:
        # Random phase prevents synchronized starts. Equal per-slot probability, independent
        # of duration, yields 20:40 short:long by exposure, including truncated episodes.
        short = wp.randf(mask_key) < 0.333333333
        kind = 1.0 if short else 2.0
        length = wp.randi(mask_key, 3, 11) if short else wp.randi(mask_key, 11, 41)
        offset = wp.randi(mask_key, 0, length)
        segment = (frame[i] + offset) // length + 1
        age = (frame[i] + offset) % length
    event = wp.rand_init(event_seed, segment)
    if segment > 0 and wp.randf(event) >= (p - whole) / (1.0 - whole):
        return
    out[i, 13] = float(wp.randi(event, 0, TEMPLATES))
    position = int(1)
    if wp.randf(event) < 0.3:
        position = 1 + int(wp.round(wp.sin(float(age) * 0.45 + wp.randf(event, 0.0, 6.2831853))))
    out[i, 14] = float(position)
    area = wp.randf(event)
    if cap <= 230:
        out[i, 15] = float(wp.randi(event, 77, cap + 1))
    elif area < 0.3:
        out[i, 15] = float(wp.randi(event, 77, 231))
    else:
        # Grow both upper bins smoothly. At full strength the split is the original 460 px.
        middle = (230 + cap) // 2
        if area < 0.7:
            out[i, 15] = float(wp.randi(event, 231, middle + 1))
        else:
            out[i, 15] = float(wp.randi(event, middle + 1, cap + 1))
    out[i, 16] = 100.0 if wp.randf(event) < 0.25 else wp.randf(event, 120.0, 700.0)
    out[i, 17] = kind


@wp.kernel
def _pixels(
    raw: wp.array3d(dtype=wp.int16),
    params: wp.array2d(dtype=float),
    keys: wp.array(dtype=int),
    bank: wp.array3d(dtype=wp.int16),
    changed: wp.array3d(dtype=wp.bool),
):
    i, y, x = wp.tid()
    if params[i, 11] == 0.0 and params[i, 15] == 0.0:
        return
    pixel = y * 48 + x
    z = float(raw[i, y, x])
    # Do not resurrect missing exposures. Renderer misses have an explicit 2500 mm code.
    if z <= 0.0:
        return
    if params[i, 15] > 0.0:
        rank = bank[int(params[i, 13]), int(params[i, 14]), pixel]
        if float(rank) < params[i, 15] and params[i, 16] < z:
            z = params[i, 16]
            changed[i, y, x] = True
            if z == 100.0:
                raw[i, y, x] = wp.int16(100)
                return
    if z < 2500.0 and params[i, 11] > 0.0:
        rng = wp.rand_init(keys[i], pixel)
        z = z + params[i, 10] + wp.randn(rng) * params[i, 11]
    raw[i, y, x] = wp.int16(wp.clamp(z, 100.0, 2500.0) + 0.5)


def _launch(kernel, dim, inputs, device):
    if device.type == "cuda":
        wp.launch(kernel, dim=dim, inputs=inputs, stream=wp.stream_from_torch(torch.cuda.current_stream(device)))
    else:
        wp.launch(kernel, dim=dim, inputs=inputs, device="cpu")


class HOIDepth:
    """No mutable event state in the captured actor. Each image uses only its replay row and clock."""

    def __init__(self, mode, seed, rank, device):
        if mode == "r0":
            raise ValueError("R0 must bypass augmentation entirely")
        wp.init()
        self.rate = MASK_RATE[mode]
        self.adaptive = int(mode == "r1-ada")
        self.seed = seed * 1024 + rank
        self.bank = torch.as_tensor(mask_ranks(), device=device)

    def parameters(self, episode, frame):
        params = torch.zeros(len(frame), 18, device=frame.device, dtype=torch.float32)
        keys = torch.empty_like(frame, dtype=torch.int32)
        _launch(
            _parameters,
            len(frame),
            [
                wp.from_torch(episode),
                wp.from_torch(frame.int()),
                self.seed,
                self.rate,
                self.adaptive,
                wp.from_torch(params),
                wp.from_torch(keys),
            ],
            frame.device,
        )
        return params, keys

    def render(self, renderer, state, episode, frame):
        params, keys = self.parameters(episode, frame)
        raw = renderer(state, calibration=params)
        changed = torch.zeros_like(raw, dtype=torch.bool)
        _launch(
            _pixels,
            raw.shape,
            [wp.from_torch(t) for t in (raw, params, keys, self.bank, changed)],
            raw.device,
        )
        return raw, params, changed
