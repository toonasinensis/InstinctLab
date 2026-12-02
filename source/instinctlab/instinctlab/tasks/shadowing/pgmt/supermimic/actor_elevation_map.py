import math
import torch

from .learners.pgmt_learner_utils import compile_function


class ActorElevationMap:
    def __init__(self, mdp, cfg, compile_sample):
        self.mdp = mdp
        self.offset_m = cfg["vertical_offset_m"]
        self.noise_m = cfg["vertical_noise_m"]
        self.tilt_m = cfg["roll_pitch_tilt_m"]
        self.yaw_rad = cfg["yaw_rotation_rad"]
        self.repeat_probability = cfg["repeat_probability"]
        if not all(
            math.isfinite(value) and value >= 0 for value in (self.offset_m, self.noise_m, self.tilt_m, self.yaw_rad)
        ):
            raise ValueError("Actor elevation map noise bounds must be finite and nonnegative")
        if not 0 <= self.repeat_probability <= 1:
            raise ValueError("Actor elevation map repeat probability must be in [0, 1]")
        xy = mdp.heightfield.local_xy
        low, high = xy.amin(dim=0), xy.amax(dim=0)
        self.tilt_coordinates = 2 * (xy - low) / (high - low).clamp_min(1e-6) - 1
        self.channels = torch.arange(1, len(xy) + 4, dtype=torch.int64, device=xy.device)
        self.sample = compile_function(self._sample, compile_sample)

    @staticmethod
    def draw_seed(shape, device, generator):
        return torch.randint(1 << 24, shape, device=device, dtype=torch.int32, generator=generator)

    def draw_offset(self, shape, device, generator):
        return (2 * torch.rand(shape, device=device, generator=generator) - 1) * self.offset_m

    @staticmethod
    def uniform(seed, channel):
        value = (seed.to(torch.int64) + channel * 0x9E3779B9) & 0xFFFFFFFF
        value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        value = ((value ^ (value >> 15)) * 0x4F1BBCDD) & 0xFFFFFFFF
        value = value ^ (value >> 16)
        return (value >> 8).to(torch.float32) * (2**-24)

    def accept(self, seed):
        return self.uniform(seed, 0) >= self.repeat_probability

    def _sample(self, pose, offset):
        values = 2 * self.uniform(pose[:, 4:5], self.channels) - 1
        yaw = pose[:, 3] + values[:, 0] * self.yaw_rad
        height, valid = self.mdp.heightfield.local(pose[:, :3], yaw)
        tilt = (values[:, None, 1:3] * self.tilt_coordinates).sum(-1) * self.tilt_m
        height = height + offset[:, None] + tilt + values[:, 3:] * self.noise_m
        return self.mdp.process_observation(height, "terrain"), valid
