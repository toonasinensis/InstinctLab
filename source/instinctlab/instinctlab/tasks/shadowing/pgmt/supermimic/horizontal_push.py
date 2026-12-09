import math
import torch


class HorizontalPush:
    def __init__(self, cfg, step_dt, num_envs, device, generator):
        self.max_speed = cfg["max_delta_speed"]
        self.probability = cfg["episode_probability"]
        if not math.isfinite(self.max_speed) or self.max_speed <= 0 or not 0 <= self.probability <= 1:
            raise ValueError("Invalid horizontal push magnitude or episode probability")
        self.first = self.step_range(cfg["first_seconds"], step_dt)
        self.repeat = self.step_range(cfg["repeat_seconds"], step_dt)
        self.generator = generator
        self.next_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)

    @staticmethod
    def step_range(seconds, dt):
        lo, hi = seconds
        if not 0 < lo <= hi or not math.isfinite(hi):
            raise ValueError("Push intervals must be finite, positive and ordered")
        first, last = math.ceil(lo / dt - 1e-7), math.floor(hi / dt + 1e-7)
        if first > last:
            raise ValueError("Push interval contains no control step")
        return first, last

    def apply(self, robot, episode_step):
        reset_ids = (episode_step == 0).nonzero().flatten()
        device = episode_step.device
        selected = torch.rand(reset_ids.shape, device=device, generator=self.generator) < self.probability
        first = torch.randint(
            self.first[0], self.first[1] + 1, reset_ids.shape, device=device, generator=self.generator
        )
        self.next_step[reset_ids] = torch.where(selected, first, -1)
        applied = episode_step == self.next_step
        ids = applied.nonzero().flatten()
        if len(ids):
            draws = torch.rand((len(ids), 2), device=device, generator=self.generator)
            angle = draws[:, 0] * (2 * math.pi)
            velocity = robot.data.root_com_vel_w.torch[ids]
            velocity[:, :2] += torch.stack((angle.cos(), angle.sin()), dim=-1) * (self.max_speed * draws[:, 1:])
            robot.write_root_com_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
            delay = torch.randint(
                self.repeat[0], self.repeat[1] + 1, ids.shape, device=device, generator=self.generator
            )
            self.next_step[ids] = episode_step[ids] + delay
        return applied
