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


class TurnFootTrackingCommand(TurnClearanceCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.turn_starts = torch.tensor([c.get("turn_start", 0) for c in self.motion.clips], device=self.device)
        self.turn_ends = torch.tensor(
            [c["release_tick"] if c["kind"] == "turn" else 0 for c in self.motion.clips], device=self.device
        )

    def turn_active(self, motion, frame, family):
        tick = frame // 11
        return (
            (family == TERRAIN_FAMILIES["flat"]) & (tick >= self.turn_starts[motion]) & (tick < self.turn_ends[motion])
        )

    @staticmethod
    def contact_cost(active, actual, reference, valid, swing_target):
        swing = swing_target > 0
        known = valid.bool() | swing
        stance = reference.bool() & ~swing
        mismatch = torch.where(stance, 1.0 - actual.float(), actual.float())
        return active * (mismatch * known).sum(-1) / known.sum(-1).clamp_min(1)

    @staticmethod
    def orientation_cost(active, rotation, reference_rotation, scale_rad):
        chord_squared = (rotation - reference_rotation).square().sum((-1, -2)) * 0.5
        return active * (chord_squared / (chord_squared + scale_rad**2)).mean(-1)


def turn_contact(env):
    c = env.command_manager.get_term("motion")
    feet = c.foot_ids
    frame = 11 * c.motion.cursor
    return c.contact_cost(
        c.turn_active(c.motion_ids, frame, c.terrain.family),
        c.contacts.contact[:, feet],
        c.reference_contacts[:, feet],
        c.reference_contact_valid[:, feet],
        c.turn_swing_target(c.motion_ids, frame, c.terrain.family),
    )


def turn_orientation(env, scale_rad):
    c = env.command_manager.get_term("motion")
    return c.orientation_cost(
        c.turn_active(c.motion_ids, 11 * c.motion.cursor, c.terrain.family),
        matrix_from_quat(c.robot_body_quat_w[:, c.foot_ids]),
        matrix_from_quat(c.body_quat_w[:, c.foot_ids]),
        scale_rad,
    )
