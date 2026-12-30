"""Task-local pre-termination reference update and pre-reset terminal observations."""

import torch

from instinctlab.envs.manager_based_rl_env import InstinctRlEnv


class PGMTTerrainEnv(InstinctRlEnv):
    overlap_collection = False
    _pending_rays = None
    terminal_checks = None
    collecting_policy_only = False

    def load_managers(self):
        # Place every initial articulation on a valid tile before observation shape probes raycast.
        robot = self.scene["robot"]
        state = robot.data.default_root_state.torch.clone()
        state[:, :3] += self.scene.env_origins
        robot.write_root_state_to_sim(state)
        self.sim.forward()
        self.scene.update(self.physics_dt)
        super().load_managers()

    def __init__(self, *args, **kwargs):
        self._transition_observers = []
        super().__init__(*args, **kwargs)
        termination = self.termination_manager.compute
        reward = self.reward_manager.compute
        observations = self.observation_manager
        compute = observations.compute

        def compute_observations(update_history=False):
            if (
                self.collecting_policy_only
                and update_history
                and self.terminal_checks is not None
                and len(self._transition_observers) == 1
            ):
                # SuperMimic consumes the policy group and derives its own
                # critic inputs. External observation reads retain all groups.
                observations._obs_buffer = {"policy": observations.compute_group("policy", update_history=True)}
                return observations._obs_buffer
            return compute(update_history=update_history)

        def compute_termination():
            motion = self.command_manager.get_term("motion")
            if self.overlap_collection:
                self._pending_rays = motion.advance(overlap=True)
            else:
                motion.advance()
            return termination()

        def compute_reward(dt):
            c = self.command_manager.get_term("motion")
            with c.reward_cache():
                return evaluate_reward(c, dt)

        def evaluate_reward(c, dt):
            values = reward(dt)
            if self._pending_rays is not None:
                # Queue termination and reward work behind the rays, then check
                # before any observer, bootstrap, reset or replay insertion.
                rays, self._pending_rays = self._pending_rays, None
                c.terrain.validate_rays(*rays)
            self.extras["step"] = {
                "PGMT/body_position_error_m": (c.body_pos_relative_w - c.robot_body_pos_w).norm(dim=-1).mean(),
                "PGMT/joint_position_error_rad": (c.joint_pos - c.robot_joint_pos).abs().mean(),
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
                self.extras["step"]["PGMT/raw/" + key] = raw.mean()
                self.extras["step"]["PGMT/effective/" + key] = effective.mean()
            self.extras["bootstrap_time_outs"] = (self.reset_time_outs & ~self.reset_terminated).clone()
            self.extras.pop("terminal_observations", None)
            bootstrap = bool(self.extras["bootstrap_time_outs"].any())
            if bootstrap and self.terminal_checks is not None and len(self._transition_observers) == 1:
                self.terminal_checks()
            elif bootstrap:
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
                        key: (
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
                observer(dt)
            return values

        self.termination_manager.compute = compute_termination
        self.reward_manager.compute = compute_reward
        observations.compute = compute_observations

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
