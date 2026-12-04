import torch

from isaaclab.utils.math import matrix_from_quat

from ..selection import TERRAIN_FAMILIES
from .command import PacketCommand


class TurnClearanceCommand(PacketCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.swing_targets = self.label_bottom.new_zeros((len(self.motion.stable), 2))
        self.sole_vertices = [
            torch.as_tensor(self.motion.vertices[self.reference.cfg.link_of_interests[i]], device=self.device)
            for i in self.foot_ids
        ]
        if len(self.sole_vertices) != 2 or not self.has_turns:
            raise ValueError("Turn clearance requires two feet and turn reference packets")
        for i in self.motion.profiles["turn"].tolist():
            clip = self.motion.clips[i]
            ticks = torch.arange(clip["turn_start"], clip["release_tick"], device=self.device)
            frames = self.label_starts[i] + 11 * ticks
            bottom = self.label_bottom[frames][:, self.foot_ids]
            swing = (bottom > 0.008) & (bottom - bottom.flip(-1) > 0.005)
            self.swing_targets[self.motion.starts[i] + ticks] = torch.where(swing, bottom, 0.0)

    def turn_swing_target(self, motion, frame, family):
        target = self.swing_targets[self.motion.starts[motion] + frame // 11]
        return torch.where((family == TERRAIN_FAMILIES["flat"])[:, None], target, 0.0)

    def turn_swing_cost(self, target, z, rotation, support, scale_m):
        offsets = torch.stack(
            [(rotation[:, i, 2] @ vertices.T).amin(dim=-1) for i, vertices in enumerate(self.sole_vertices)], dim=-1
        )
        actual = z + offsets - support[:, None]
        shortfall = (target - actual).clamp_min(0)
        return torch.where(target > 0, -torch.expm1(-shortfall / scale_m), 0.0).sum(-1)


def turn_swing_clearance(env, scale_m):
    c = env.command_manager.get_term("motion")
    target = c.turn_swing_target(c.motion_ids, 11 * c.motion.cursor, c.terrain.family)
    return c.turn_swing_cost(
        target,
        c.robot_body_pos_w[:, c.foot_ids, 2],
        matrix_from_quat(c.robot_body_quat_w[:, c.foot_ids]),
        c.terrain.support_z,
        scale_m,
    )
