import math
import torch

from ..selection import TERRAIN_FAMILIES
from .actor_height_scan import actor_scan_pose
from .learners.pgmt_learner_utils import compile_function


class ActorElevationMap:
    def __init__(self, mdp, cfg, compile_sample):
        self.mdp = mdp
        self.offset_m = cfg["vertical_offset_m"]
        self.noise_m = cfg["vertical_noise_m"]
        self.tilt_m = cfg["roll_pitch_tilt_m"]
        self.yaw_rad = cfg["yaw_rotation_rad"]
        self.repeat_probability = cfg["repeat_probability"]
        self.standing_noise_m = cfg.get("standing_noise_m", 0.0)
        self.side_noise_m = cfg.get("side_noise_m", 0.0)
        self.flat_noise_m = cfg.get("flat_noise_m", 0.0)
        self.flat_turn_noise_m = cfg.get("flat_turn_noise_m", 0.0)
        self.flat_turn_noise_probability = cfg.get("flat_turn_noise_probability", 0.5)
        self.other_flat_episode_probability = cfg.get("other_flat_episode_probability", 0.0)
        foot_radius = cfg.get("standing_foot_radius_m", 0.26)
        center_half_width = cfg.get("center_half_width_m", 0.20)
        if not all(
            math.isfinite(value) and value >= 0
            for value in (self.offset_m, self.noise_m, self.tilt_m, self.yaw_rad, self.flat_noise_m)
        ):
            raise ValueError("Actor elevation map noise bounds must be finite and nonnegative")
        if not 0 <= self.repeat_probability <= 1:
            raise ValueError("Actor elevation map repeat probability must be in [0, 1]")
        if not math.isfinite(self.standing_noise_m) or self.standing_noise_m < 0:
            raise ValueError("Standing elevation map noise must be finite and nonnegative")
        if not math.isfinite(self.side_noise_m) or self.side_noise_m < 0:
            raise ValueError("Side elevation map noise must be finite and nonnegative")
        if not math.isfinite(self.flat_turn_noise_m) or self.flat_turn_noise_m < 0:
            raise ValueError("Flat turn elevation map noise must be finite and nonnegative")
        if not 0 <= self.flat_turn_noise_probability <= 1:
            raise ValueError("Flat turn elevation map noise probability must be in [0, 1]")
        if not 0 <= self.other_flat_episode_probability <= 1:
            raise ValueError("Other flat episode noise probability must be in [0, 1]")
        if self.other_flat_episode_probability and not self.flat_turn_noise_m:
            raise ValueError("Other flat episode noise requires a nonzero flat turn noise amplitude")
        if self.flat_turn_noise_m:
            turns = mdp.command.motion.profiles["turn"]
            if not len(turns):
                raise ValueError("Flat turn elevation map noise requires turn motion packets")
            self.turn_clips = torch.zeros_like(mdp.command.label_starts, dtype=torch.bool)
            self.turn_clips[turns] = True
        self.foot_noise_m = max(self.standing_noise_m, self.flat_turn_noise_m)
        if self.foot_noise_m and (not math.isfinite(foot_radius) or foot_radius <= 0):
            raise ValueError("Standing foot radius must be finite and positive")
        if self.side_noise_m and (not math.isfinite(center_half_width) or center_half_width < 0):
            raise ValueError("Elevation map center half width must be finite and nonnegative")
        self.foot_radius_squared = foot_radius**2
        self.feet_xy = compile_function(self._feet_xy, compile_sample) if self.foot_noise_m else None
        xy = mdp.heightfield.local_xy
        self.side_mask = xy[:, 1].abs() > center_half_width + 1e-6 if self.side_noise_m else None
        self.keep_cells = torch.ones_like(xy[:, 1], dtype=torch.bool) if self.flat_noise_m else self.side_mask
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

    def _feet_xy(self, state):
        feet, *_ = self.mdp.rewards.support_kinematics.forward(state, None, None, velocities=False)
        return feet[..., :2].flatten(1)

    def capture_pose(self, state, seed, motion, family, other_flat_episode=False):
        pose = torch.cat((actor_scan_pose(state, self.mdp.state_layout), seed[:, None]), dim=-1)
        if self.foot_noise_m:
            strength = torch.zeros_like(seed, dtype=state.dtype)
            if self.standing_noise_m:
                standing = motion >= self.mdp.command.walking_clip_count
                strength = standing * self.standing_noise_m
            if self.flat_turn_noise_m:
                eligible = (self.turn_clips[motion] | other_flat_episode) & (family == TERRAIN_FAMILIES["flat"])
                selected = self.uniform(seed, -1) < self.flat_turn_noise_probability
                strength = torch.maximum(strength, (eligible & selected) * self.flat_turn_noise_m)
            pose = torch.cat((pose, (strength / self.foot_noise_m)[:, None], self.feet_xy(state.detach())), dim=-1)
        if self.flat_noise_m:
            flat = family == TERRAIN_FAMILIES["flat"]
            pose = torch.cat((pose, flat[:, None]), dim=-1)
        return pose

    def _sample(self, pose, offset):
        values = 2 * self.uniform(pose[:, 4:5], self.channels) - 1
        yaw = pose[:, 3] + values[:, 0] * self.yaw_rad
        height, valid = self.mdp.heightfield.local(pose[:, :3], yaw)
        tilt = (values[:, None, 1:3] * self.tilt_coordinates).sum(-1) * self.tilt_m
        height = height + offset[:, None] + tilt + values[:, 3:] * self.noise_m
        if self.foot_noise_m:
            strength = self._outside_feet(pose, yaw) * (pose[:, 5:6] * self.foot_noise_m)
        else:
            strength = height.new_zeros(())
        if self.side_mask is not None:
            strength = torch.maximum(strength, self.side_mask * self.side_noise_m)
        if self.flat_noise_m:
            strength = torch.maximum(strength, pose[:, -1:] * self.flat_noise_m)
        if self.foot_noise_m or self.side_noise_m or self.flat_noise_m:
            noise = 2 * self.uniform(pose[:, 4:5], self.channels[3:] + len(self.channels)) - 1
            noisy = (height + noise * strength).clamp(-5, 5)
            height = torch.where(strength > 0, noisy, height)
        return self.mdp.process_observation(height, "terrain"), valid

    def _outside_feet(self, pose, yaw):
        feet = pose[:, 6:-1] if self.flat_noise_m else pose[:, 6:]
        foot_xy = feet.reshape(len(pose), -1, 2)
        x, y = self.mdp.heightfield.local_xy.unbind(-1)
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        sample_xy = torch.stack((c * x - s * y, s * x + c * y), -1) + pose[:, None, :2]
        distance_squared = (sample_xy[:, :, None] - foot_xy[:, None]).square().sum(-1)
        protected = (distance_squared <= self.foot_radius_squared).any(-1)
        return ~protected
