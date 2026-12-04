import torch

from ..mdp.curriculum_commands import Scan187Motion


class LandingMotion(Scan187Motion):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.phase = torch.zeros_like(self.motion_ids)
        self.remaining = self.phase.clone()
        self.hold_steps = self.phase.clone()
        self.settled_steps = self.phase.clone()
        self.longest_settled = self.phase.clone()
        self.speed = torch.zeros_like(self.phase, dtype=torch.float)
        self.resumed_on_platform = torch.zeros_like(self.phase, dtype=torch.bool)
        self.bounds = torch.zeros((self.num_envs, 2), device=self.device)
        self.half_width = torch.zeros_like(self.speed)
        self.all_ids = torch.arange(self.num_envs, device=self.device)

    @property
    def frame_ids(self):
        return self.label_starts[self.motion_ids]

    def flat_or_standing(self, family, motion, frame=None):
        return (family == 0) | (self.phase[motion] == 2)

    def reset_placement(self, ids):
        if isinstance(ids, slice):
            ids = self.all_ids[ids]
        if not len(ids):
            return
        self.motion.reset_streams(ids)
        self.phase[ids] = 0
        self.resumed_on_platform[ids] = False
        self.settled_steps[ids] = 0
        self.longest_settled[ids] = 0
        self.speed[ids] = torch.empty(len(ids), device=self.device).uniform_(0.55, 0.85)
        self.hold_steps[ids] = torch.randint(50, 201, (len(ids),), device=self.device)
        self.remaining[ids] = self.hold_steps[ids]
        super().reset_placement(ids)
        t = self.env.scene.terrain
        self.bounds[ids] = self.terrain.stair_landing_edges[t.terrain_types[ids], t.terrain_levels[ids], 0, 0]
        self.half_width[ids] = self.terrain.stair_lane_sections[t.terrain_types[ids], t.terrain_levels[ids], 0, 1]
        self.bounds[ids] += t.env_origins[ids, :1]

    def advance(self):
        x = self.robot_anchor_pos_w[:, 0]
        feet_x = self.robot_body_pos_w[:, self.foot_ids, 0]
        on_top = ((feet_x >= self.bounds[:, :1]) & (feet_x <= self.bounds[:, 1:])).all(-1)
        foot_y = self.robot_body_pos_w[:, self.foot_ids, 1] - self.env.scene.terrain.env_origins[:, 1:2]
        on_top &= (foot_y.abs() < self.half_width[:, None]).all(-1)
        settled = on_top & (self.robot_anchor_lin_vel_w[:, :2].norm(dim=-1) < 0.18)
        approaching = self.phase == 0
        braking = self.phase == 1
        neutral = braking | (self.phase == 2)
        self.phase[approaching & (x >= self.bounds[:, 0] + 0.24)] = 1
        self.phase[braking & settled] = 2
        self.settled_steps.copy_(torch.where(neutral & settled, self.settled_steps + 1, 0))
        torch.maximum(self.longest_settled, self.settled_steps, out=self.longest_settled)
        self.remaining[neutral] -= 1
        resuming = neutral & (self.remaining <= 0)
        self.resumed_on_platform[resuming] = on_top[resuming]
        exited = (self.phase == 3) & self.resumed_on_platform & (feet_x.min(-1).values > self.bounds[:, 1])
        self.phase[exited] = 4
        self.phase[resuming] = 3
        drive = torch.where((self.phase == 0) | (self.phase >= 3), self.speed, 0)
        windows = [s.tick((0, v, 0, 0, 0, 0)) for s, v in zip(self.motion.streams, drive.tolist(), strict=True)]
        self.motion.write_windows(self.all_ids, windows)
        self.reference._reference_frame_timestamp.fill_(-1)
        self.reference._is_outdated_torch.fill_(True)
        super().advance()
