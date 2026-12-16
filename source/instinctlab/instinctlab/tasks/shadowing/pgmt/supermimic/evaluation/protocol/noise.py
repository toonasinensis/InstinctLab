"""Evaluation-only observation noise keyed by (case, control step, term, element).

The training task draws observation noise from torch's global generator, which resets, other
environments' terminations and earlier batches also consume. Here every noise value is a pure
function of the protocol case id, the control step since the batch reset, the observation term and
the element index, with the same uniform distribution and bounds as the pinned task. The training
path is untouched: the evaluator swaps the callable on its own resolved term configurations.
"""

import torch

MODE = "keyed-uniform-v1"
# splitmix64 constants as signed int64 (torch has no uint64 arithmetic on CUDA).
_GOLDEN = 0x9E3779B97F4A7C15 - (1 << 64)
_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_M2 = 0x94D049BB133111EB - (1 << 64)
_STEP_STRIDE = 1 << 12  # > horizon + safety steps
_TERM_STRIDE = 1 << 8  # > number of noisy terms


def _shr(z, s):
    """Logical right shift of int64 values."""
    return (z >> s) & ((1 << (64 - s)) - 1)


def _mix(z):
    z = z + _GOLDEN
    z = (z ^ _shr(z, 30)) * _M1
    z = (z ^ _shr(z, 27)) * _M2
    return z ^ _shr(z, 31)


def keyed_uniform(case, step, term, shape):
    """U[0, 1) float32 of shape (len(case), *shape); identical for identical (case, step, term, element)."""
    if not 0 <= step < _STEP_STRIDE or not 0 <= term < _TERM_STRIDE:
        raise ValueError("step or term outside the keyed noise range")
    case = case.to(torch.int64)
    numel = 1
    for s in shape:
        numel *= int(s)
    key = _mix((case * _STEP_STRIDE + step) * _TERM_STRIDE + term)  # (N,)
    element = torch.arange(numel, device=case.device, dtype=torch.int64)
    z = _mix(key[:, None] ^ _mix(element)[None, :])
    u = _shr(z, 40).to(torch.float32) * (1.0 / (1 << 24))  # 24 bits: exact in float32, never 1.0
    return u.reshape(len(case), *shape)


class NoiseContext:
    """Per-batch keys and optional recording of the noise actually applied."""

    def __init__(self, mode=MODE):
        if mode not in (MODE, "global"):
            raise ValueError(mode)
        self.mode = mode
        self.case = None
        self.step = 0
        self.record = None

    def begin(self, case, steps=None):
        """case: int64 tensor (num_envs,) of protocol case ids. steps: record per-step checksums if given."""
        self.case = case
        self.step = 0
        self.record = None if steps is None else torch.zeros(steps + 1, len(case), dtype=torch.float64, device=case.device)
        self._seen = set()

    def note(self, term, noise):
        """Record each (step, term) once, whatever the number of observation computations in that step."""
        if self.record is None or self.step >= len(self.record) or (self.step, term) in self._seen:
            return
        self._seen.add((self.step, term))
        flat = noise.reshape(len(self.case), -1).to(torch.float64)
        weights = torch.arange(1, flat.shape[1] + 1, device=flat.device, dtype=torch.float64)
        self.record[self.step] += (flat * weights).sum(-1) * (term + 1)


class KeyedUniformNoise:
    """Drop-in for isaaclab uniform_noise(data, cfg): same bounds and operation, keyed randomness."""

    def __init__(self, context, term):
        self.context = context
        self.term = term

    def __call__(self, data, cfg):
        from isaaclab.utils.noise.noise_model import _apply_noise, _move_params_to_device

        _move_params_to_device(cfg, data, "n_min", "n_max")
        if self.context.mode == MODE:
            u = keyed_uniform(self.context.case, self.context.step, self.term, data.shape[1:]).to(data.dtype)
        else:
            u = torch.rand_like(data)
        noise = u * (cfg.n_max - cfg.n_min) + cfg.n_min
        self.context.note(self.term, noise)
        return _apply_noise(data, noise, cfg.operation)


def install(observation_manager, context):
    """Replace every uniform-noise callable of the resolved observation terms. Other noise types refuse."""
    from isaaclab.utils.noise import noise_cfg, noise_model

    installed = []
    term = 0
    for group, cfgs in observation_manager._group_obs_term_cfgs.items():
        for name, cfg in zip(observation_manager._group_obs_term_names[group], cfgs):
            if cfg.noise is None:
                continue
            func = cfg.noise.func
            same = func is noise_model.uniform_noise or (
                getattr(func, "__name__", None) == "uniform_noise" and getattr(func, "__module__", "").endswith("noise_model")
            )
            if not isinstance(cfg.noise, noise_cfg.UniformNoiseCfg) or not same:
                raise NotImplementedError(f"{group}/{name}: only isaaclab uniform_noise is supported, got {cfg.noise}")
            cfg.noise.func = KeyedUniformNoise(context, term)
            installed.append(dict(term=term, name=f"{group}/{name}", n_min=_plain(cfg.noise.n_min),
                                  n_max=_plain(cfg.noise.n_max), operation=cfg.noise.operation))
            term += 1
    return installed


def _plain(v):
    return v.tolist() if isinstance(v, torch.Tensor) else float(v)
