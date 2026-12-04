"""Task-local pre-termination reference update and pre-reset terminal observations."""

import torch

from instinctlab.envs.manager_based_rl_env import InstinctRlEnv

from .selection import terrain_column_names
from .stair_lane_terrain import LANE_NAMES, stair_lane_spawn_x


class PGMTTerrainEnv(InstinctRlEnv):
    def load_managers(self):
        # Place every initial articulation on a valid tile before observation shape probes raycast.
        robot = self.scene["robot"]
        state = robot.data.default_root_state.torch.clone()
        state[:, :3] += self.scene.env_origins
        terrain = self.scene.terrain
        generator = terrain.cfg.terrain_generator if terrain is not None else None
        if generator is not None and any(name in generator.sub_terrains for name in LANE_NAMES):
            names = terrain_column_names(generator.sub_terrains, generator.num_cols)
            lane_columns = torch.tensor([name in LANE_NAMES for name in names], device=state.device)
            state[:, 0] += lane_columns[terrain.terrain_types] * stair_lane_spawn_x(generator.size[0] / 2)
        robot.write_root_state_to_sim(state)
        self.sim.forward()
        self.scene.update(self.physics_dt)
        super().load_managers()

    def __init__(self, *args, **kwargs):
        self._transition_observers = []
        super().__init__(*args, **kwargs)
        termination = self.termination_manager.compute
        reward = self.reward_manager.compute

        def compute_termination():
            motion = self.command_manager.get_term("motion")
            motion.advance()
            reset = termination()
            if motion.terrain.ray_miss_ids is not None:
                self.termination_manager.time_outs[motion.terrain.ray_miss_ids] = False
            return reset

        def compute_reward(dt):
            c = self.command_manager.get_term("motion")
            missed = c.terrain.ray_miss_ids
            values = reward(dt, skip_env_ids=missed)

            def valid_rows(value):
                return value if missed is None else value.index_fill(0, missed, 0)

            def mean(value):
                return valid_rows(value).mean()

            self.extras["step"] = {
                "PGMT/body_position_error_m": mean((c.body_pos_relative_w - c.robot_body_pos_w).norm(dim=-1)),
                "PGMT/joint_position_error_rad": mean((c.joint_pos - c.robot_joint_pos).abs()),
                "PGMT/terrain_level": c.terrain.level.float().mean(),
                "PGMT/terrain_gate": c.metrics["terrain_gate"].mean(),
                "PGMT/failures": self.reset_terminated.float().sum(),
                "PGMT/completions": (
                    (self.termination_manager.get_term("time_out") & ~self.reset_terminated).float().sum()
                ),
                "PGMT/episodes": self.reset_buf.float().sum(),
            }
            if "initial_time_out" in self.termination_manager.active_terms:
                self.extras["step"]["PGMT/initial_truncations"] = (
                    (self.termination_manager.get_term("initial_time_out") & ~self.reset_terminated).float().sum()
                )
            for key, (raw, effective) in c.reward_errors.items():
                self.extras["step"]["PGMT/raw/" + key] = mean(raw)
                self.extras["step"]["PGMT/effective/" + key] = mean(effective)
            self.extras["bootstrap_time_outs"] = (self.reset_time_outs & ~self.reset_terminated).clone()
            self.extras.pop("terminal_observations", None)
            if self.extras["bootstrap_time_outs"].any():
                # Take one terminal history frame and restore the buffers; normal compute appends once.
                saved = []
                for group in self.observation_manager._group_obs_term_history_buffer.values():
                    for buffer in group.values():
                        saved.append(
                            (
                                buffer,
                                buffer._need_reset,
                                buffer._num_pushes.clone(),
                                buffer._buffer.clone() if buffer._buffer is not None else None,
                            )
                        )
                try:
                    terminal = self.observation_manager.compute(update_history=True)
                    self.extras["terminal_observations"] = {
                        key: valid_rows(
                            torch.cat([v.reshape(self.num_envs, -1) for v in value.values()], -1).clone()
                            if isinstance(value, dict)
                            else value.clone()
                        )
                        for key, value in terminal.items()
                    }
                finally:
                    for buffer, need_reset, pushes, data in saved:
                        buffer._need_reset = need_reset
                        buffer._num_pushes.copy_(pushes)
                        if data is not None:
                            buffer._buffer.copy_(data)
            for observer in tuple(self._transition_observers):
                observed_reward = observer(dt)
                if observed_reward is not None:
                    values = observed_reward
            return values

        self.termination_manager.compute = compute_termination
        self.reward_manager.compute = compute_reward

    def add_transition_observer(self, observer):
        """Observe post-physics, post-reward state before resets change any buffers."""
        self._transition_observers.append(observer)

    def remove_transition_observer(self, observer):
        self._transition_observers.remove(observer)

    def reward_terms(self, names, dt):
        """Current weighted reward terms including dt, in the requested order."""
        return torch.stack(
            [
                self.reward_manager._termwise_reward_buf[group][term] * dt
                for group, term in (name.split("/") for name in names)
            ],
            -1,
        )
