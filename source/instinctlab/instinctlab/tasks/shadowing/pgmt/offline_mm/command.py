import math
import torch
from itertools import accumulate

from ..mdp.curriculum_commands import Scan187Motion


class PacketCommand(Scan187Motion):
    uses_landing_edges = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.role = torch.zeros_like(self.motion_ids)
        self.stop_at_bottom = torch.zeros_like(self.role, dtype=torch.bool)
        self.flat_release = self.role.clone()
        self.target_bounds = torch.zeros((self.num_envs, 2), device=self.device)
        self.ids = torch.arange(self.num_envs, device=self.device)
        self.flat_columns = (self.terrain.column_families == 0).nonzero().flatten()
        self.lanes = self.terrain.stair_lane_columns.nonzero().flatten()
        self.sampling_contract["mm_manifest"] = self.motion.motion_data_key
        self.has_turns = self.motion.profiles["turn"].numel() > 0
        default = [0.20, 0.15, 0.20, 0.20, 0.15, 0.10] if self.has_turns else [0.30, 0.15, 0.20, 0.20, 0.15]
        self.has_backward = self.motion.profiles["backward"].numel() > 0
        if self.has_backward:
            if not self.has_turns or "episode_mixture" not in self.motion.index:
                raise ValueError("Backward packets require the seven-role MM episode mixture")
            default = [*default, 0.0]
        mixture = self.motion.index.get("episode_mixture", default)
        if len(mixture) != len(default) or min(mixture) < 0 or not math.isclose(sum(mixture), 1):
            raise ValueError("Invalid offline MM episode mixture")
        self.sampling_contract["episode_mixture"] = mixture
        order = [0, 5, 1, 2, 3, 4] if self.has_turns else [0, 1, 2, 3, 4]
        if self.has_backward:
            order.append(6)
        self.role_order = torch.tensor(order, device=self.device)
        self.role_boundaries = torch.tensor(list(accumulate(mixture[i] for i in order))[:-1], device=self.device)
        self.flat_release_fraction = 0.4 * mixture[0]

    def assign_reset_terrain(self, ids, terrain):
        draw = torch.rand(len(ids), device=self.device)
        role = self.role_order[torch.bucketize(draw, self.role_boundaries)]
        self.role[ids] = role
        self.stop_at_bottom[ids] = (role == 4) & (torch.rand(len(ids), device=self.device) < 0.5)
        self.flat_release[ids] = torch.where(
            draw < self.flat_release_fraction, torch.randint(90, 340, role.shape, device=self.device), 99999
        )
        flat = self.flat_columns[torch.randint(len(self.flat_columns), role.shape, device=self.device)]
        lane = self.lanes[torch.randint(len(self.lanes), role.shape, device=self.device)]
        terrain.terrain_types[ids] = torch.where((role < 2) | (role >= 5), flat, lane)
        terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]
        self.reset_roles = role
        self.motion.cursor[ids] = 0

    def _sample_terrain_motions(self, family, level, columns):
        index = torch.randint(len(self.motion.profiles["walk"]), family.shape, device=self.device)
        motion = torch.where(
            self.reset_roles == 1, self.motion.profiles["stand"][index], self.motion.profiles["walk"][index]
        )
        if self.has_turns:
            turns = self.motion.profiles["turn"]
            index = torch.randint(len(turns), family.shape, device=self.device)
            motion = torch.where(self.reset_roles == 5, turns[index], motion)
        if self.has_backward:
            backward = self.motion.profiles["backward"]
            index = torch.randint(len(backward), family.shape, device=self.device)
            motion = torch.where(self.reset_roles == 6, backward[index], motion)
        return motion

    def reset_placement(self, ids):
        if isinstance(ids, slice):
            ids = self.ids[ids]
        super().reset_placement(ids)
        t = self.env.scene.terrain
        self.target_bounds[ids] = (
            self.terrain.stair_landing_edges[
                t.terrain_types[ids], t.terrain_levels[ids], 0, (self.role[ids] == 4).long()
            ]
            + t.env_origins[ids, :1]
        )

    @property
    def frame_ids(self):
        return self.label_starts[self.motion_ids] + 11 * self.motion.cursor

    def stable_reference(self, motion, frame=None):
        tick = self.motion.cursor if frame is None else frame // 11
        return self.motion.stable[self.motion.starts[motion] + tick]

    def flat_or_standing(self, family, motion, frame=None):
        return (family == 0) | self.stable_reference(motion, frame)

    @staticmethod
    def standing_cost(action_rate, pelvis_velocity, foot_velocity, contact):
        slip = (foot_velocity[..., :2].square().sum(-1) * contact).sum(-1)
        return 0.25 * action_rate + pelvis_velocity[..., :2].square().sum(-1) + slip

    def advance(self):
        bank = self.motion
        row = bank.starts[self.motion_ids] + bank.cursor
        x = self.robot_anchor_pos_w[:, 0]
        earliest = self.target_bounds[:, 0]
        ready = (
            (x >= earliest)
            & (x < self.target_bounds[:, 1])
            & (x + bank.brake[row].clamp_min(0) >= self.target_bounds.mean(-1) - 0.20)
        )
        use = (bank.branch[row] >= 0) & (
            (((self.role == 3) | (self.role == 4)) & ready) | ((self.role == 0) & (bank.cursor >= self.flat_release))
        )
        use &= (self.role != 3) | bank.aligned[bank.branch[row].clamp_min(0)]
        self.motion_ids.copy_(torch.where(use, bank.branch[row], self.motion_ids))
        bank.cursor.copy_(torch.where(use, 0, torch.minimum(bank.cursor + 1, bank.ticks[self.motion_ids] - 1)))
        bank._assigned_env_motion_selection.copy_(self.motion_ids)
        self.reference._reference_frame_timestamp.fill_(-1)
        self.reference._is_outdated_torch.fill_(True)
        super().advance()


def packet_end(env):
    command = env.command_manager.get_term("motion")
    end = torch.where(
        command.stop_at_bottom, command.motion.resume_tick[command.motion_ids], command.motion.ticks[command.motion_ids]
    )
    return command.motion.cursor + 1 >= end
