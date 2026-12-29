"""Reference-aware failure rules. three second recovery on eligible clips after flat warmup."""

import torch
from .recovery import WINDOW as RECOVERY_WINDOW

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply_inverse


class InitialTimeOut(ManagerTermBase):
    """Stagger the first episode after startup or the switch from flat warmup to terrain."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._generator = torch.Generator(device=self.device).manual_seed(env.cfg.seed + 15013)
        self.limits = torch.empty(self.num_envs, dtype=torch.long, device=self.device)
        self.stagger()

    def stagger(self):
        """Sample one new deadline per environment without changing its real episode age."""
        self.limits.random_(1, self._env.max_episode_length + 1, generator=self._generator)

    def __call__(self, env):
        return (self.limits < env.max_episode_length) & (env.episode_length_buf >= self.limits)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        # The wrapper and runner both reset before stepping. Preserve the first
        # deadline across those calls; any actual episode ending consumes it.
        used = self._env.episode_length_buf[ids] > 0
        self.limits[ids] = self.limits[ids].masked_fill(used, self._env.max_episode_length)


def motion_end(env):
    c = env.command_manager.get_term("motion")
    return c.reference.assigned_motion_lengths - c.reference._timestamp_torch <= 0.2 + 1e-6


def tile_exit(env):
    return env.command_manager.get_term("motion").terrain.outside


def height_failure(env, threshold=0.4):
    c = env.command_manager.get_term("motion")
    return torch.where(c.fall_by_motion[c.motion_ids], c.recovery_age >= RECOVERY_WINDOW, (c.anchor_pos_w[:, 2] - c.robot_anchor_pos_w[:, 2]).abs() > threshold)


def tilt_failure(env, threshold=1.0):
    c = env.command_manager.get_term("motion")
    gravity = c.robot.data.GRAVITY_VEC_W.torch
    ref = quat_apply_inverse(c.anchor_quat_w, gravity)
    actual = quat_apply_inverse(c.robot_anchor_quat_w, gravity)
    angle = torch.acos(torch.nn.functional.cosine_similarity(ref, actual).clamp(-1, 1))
    return torch.where(c.fall_by_motion[c.motion_ids], c.drift > 2.5, angle > threshold)


def body_failure(env, threshold=0.65):
    c = env.command_manager.get_term("motion")
    # Same aligned target and lower-body tolerance as reward; upper-body remains strict.
    error = (c.body_pos_relative_w - c.robot_body_pos_w).norm(dim=-1)
    lower, _ = c.tracking_indices["lower"]
    error[:, lower] = c.terrain.tolerance(error[:, lower], c.cfg.tolerance_position_m)
    return ~c.fall_by_motion[c.motion_ids] & (error.amax(-1) > threshold)
