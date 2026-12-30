"""PGMT terrain imagination. Actor, critic, returns and optimizer live in learners.

Rewards are finalized over the trajectory to retain batched FK. The step extras
explicitly declare this deferred reward contract; no zero reward is presented as
an actual environment reward.
"""

import torch
from tensordict import TensorDict

from ..learners.pgmt_learner_utils import compile_function
from .motion_tracking_env import MotionTrackingEnv


def match_rollout(original, replay):
    """Use the rollout value with the replay derivative, avoiding tiny-batch drift at contacts."""
    return original.detach() + (replay - replay.detach())


class PGMTWorldModelEnv(MotionTrackingEnv):
    actor_scan = None
    encoded_scan = False
    share_foot_fk = False
    critic_buffer = None

    def __init__(self, dynamics, mdp, context, replay, foot_rewards, analytic_foot, options):
        self.dynamics, self.mdp, self.xi, self.replay_buffer = dynamics, mdp, context, replay
        self.representation = dynamics.representation
        self.rewards, self.foot_rewards, self.analytic_foot = mdp.rewards, foot_rewards, analytic_foot
        self.options, self.execution = options, options.execution
        self.horizon, self.num_envs = options.policy.horizon, options.policy.batch_size
        self.history_length = options.collection.history_length
        self.device = context.device
        self._num_actions = self.representation.layout.joints
        self.share_foot_fk = self.execution.share_foot_fk
        if self.share_foot_fk and dynamics.foot_patch is None:
            raise ValueError("Sharing ankle transforms requires the Height187 foot patch")
        chain = options.execution.compile == "chain"
        self.features_forward = compile_function(self.features, chain)
        self.step_forward = compile_function(self.transition, chain)
        bodies = self.rewards.bodies
        if self.execution.fused_body_fk and self.device.type == "cuda":
            from ..utils.g1_body_fk import G1BodyKinematics

            bodies = G1BodyKinematics(self.rewards)
        self.bodies_forward = compile_function(bodies, chain)
        self.rewards_forward = compile_function(self.evaluate_rewards, options.execution.compile != "none")

    @staticmethod
    def start(data):
        names = ("motion", "frame", "placement_position", "placement_rotation", "level", "family")
        return {key: data[key][:, 0] for key in names} | {"env_id": data["env_id"]}

    def rollout_contexts(self, data):
        batch, steps = len(data["env_id"]), self.horizon + 1
        if self.execution.compact_references:
            return TensorDict(self.mdp.context(self.start(data), steps=steps), batch_size=[steps, batch])
        start = TensorDict(self.start(data), batch_size=[batch]).expand(steps, batch).reshape(-1)
        offsets = torch.arange(steps, device=self.device).repeat_interleave(batch)[:, None]
        return TensorDict(self.mdp.context(start, offsets), batch_size=[steps * batch]).reshape(steps, batch)

    def prepare(self, data, generator, *, defer_contexts=False):
        batch = len(data["env_id"])
        proprio, observation = self.mdp.draw_rollout_noise(batch, self.horizon, generator)
        inputs = TensorDict(
            dict(
                data=TensorDict(data, batch_size=[]),
                prev_action=data["previous_action"][:, 0],
                sim_ctx=self.xi[data["env_id"]],
                proprio_noise=TensorDict(proprio, batch_size=[self.horizon, batch]),
                observation_noise=TensorDict(observation, batch_size=[self.horizon + 1, batch]),
            ),
            batch_size=[],
        )
        if self.actor_scan is not None:
            inputs["scan"] = self.actor_scan.prepare(data, self.horizon)
        if not defer_contexts:
            inputs["contexts"] = self.rollout_contexts(data)
        return inputs

    def features(self, state, history, support, context, ids, noise):
        obs, valid = self.mdp.observations(state, history, support, context, noise)
        return self.mdp.value_features(state, obs, support, context, self.xi[ids]), obs, valid

    def replay_path(self, step, rows):
        """Views of the recorded trajectory. Gather only selected rows inside the compiled step."""
        return rows, self.actions[step].detach(), self.states[step + 1].detach(), self.supports[step].detach()

    def transition(
        self,
        state,
        history,
        support,
        previous_action,
        action,
        observation,
        context,
        ids,
        proprio_noise,
        observation_noise,
        replay=None,
        clearance=None,
    ):
        if replay is not None:
            rows, actions, states, supports = replay
            action = match_rollout(actions[rows], action)
        successor, logits = self.dynamics.predict_transition(
            state,
            action,
            previous_action,
            observation[:, self.mdp.observation_layout["terrain"]],
            self.xi[ids],
            recompute=replay is None and self.execution.wm_recompute,
            **({} if clearance is None else {"clearance": clearance}),
        )
        if replay is not None:
            successor = match_rollout(states[rows], successor)
        feet = None
        if clearance is not None:
            feet, rotations = self.dynamics.foot_patch.poses(successor)
        result = self.finish_transition(
            successor,
            logits,
            history,
            support,
            action,
            context,
            ids,
            proprio_noise,
            observation_noise,
            replay_support=None if replay is None else supports[rows],
            feet=feet,
        )
        if feet is None:
            return result
        # The successor becomes the input of the next step. Reuse its ankle
        # transforms while keeping both gradients into the shared pose.
        return (*result, self.dynamics.foot_patch.clearance(feet, rotations))

    def finish_transition(
        self,
        successor,
        logits,
        history,
        support,
        action,
        context,
        ids,
        proprio_noise,
        observation_noise,
        replay_support=None,
        feet=None,
    ):
        if feet is None:
            next_support, support_valid = self.rewards.support_from_state(successor, support, context, ids)
        else:
            next_support, support_valid = self.rewards.support_from_feet(successor, support, context, feet[..., :2])
        if replay_support is not None:
            next_support = match_rollout(replay_support, next_support)
        history = torch.cat(
            (history[:, 1:], self.mdp.proprioception(successor, action, ids, proprio_noise)[:, None]), 1
        )
        features, observation, valid = self.features(successor, history, next_support, context, ids, observation_noise)
        return (
            successor,
            history,
            next_support,
            action,
            features,
            observation,
            support_valid & valid & context["reference_valid"],
            logits,
        )

    def _on_reset(self, inputs):
        self.data = data = inputs["data"].to_dict()
        self.contexts = [row.to_dict() for row in inputs["contexts"].unbind(0)]
        self.proprio_noise = [row.to_dict() for row in inputs["proprio_noise"].unbind(0)]
        self.observation_noise = [row.to_dict() for row in inputs["observation_noise"].unbind(0)]
        self.ids = data["env_id"]
        self.state, self.history, self.support, self.previous_action = (
            data[k][:, 0].contiguous() for k in ("state", "history", "support", "previous_action")
        )
        features, self.observation, self.valid = self.features_forward(
            self.state, self.history, self.support, self.contexts[0], self.ids, self.observation_noise[0]
        )
        # The critic and the return targets read a detached trajectory. Only
        # the terminal bootstrap is differentiated. Store each row once and
        # keep the live feature until the next step, including the last one.
        self.critic_features = self.critic_buffer
        if self.critic_features is None:
            self.critic_features = features.new_empty(len(self.ids), len(self.contexts), features.shape[-1])
        self.critic_features[:, 0].copy_(features.detach())
        self.current_features, self.states = features, [self.state]
        self.actions, self.previous_actions, self.supports, self.logits = [], [], [], []
        self._rollout_step = 0
        self.encoded_scan = "refresh_rows" in inputs
        self.clearance = self.dynamics.foot_patch(self.state) if self.share_foot_fk else None
        if self.actor_scan is not None:
            self.scan_inputs = inputs["scan"]
            self.held_scan = self.actor_scan.rollout(self.scan_inputs, self.state, 0, None)

    def release_rollout(self):
        """Drop per-iteration references before allocating a CUDA Graph private pool."""
        for name in (
            "data",
            "contexts",
            "proprio_noise",
            "observation_noise",
            "critic_features",
            "current_features",
            "actions",
            "previous_actions",
            "states",
            "supports",
            "logits",
            "observation",
            "history",
            "state",
            "support",
            "previous_action",
            "clearance",
            "aux_state",
            "rep_state",
            "joint_state",
            "last_actions",
            "scan_inputs",
            "held_scan",
            "visual_path",
            "latent",
            "sim_ctx",
            "valid",
            "ids",
            "phase",
            "groups",
        ):
            self.__dict__.pop(name, None)

    def _unpack_initial_states(self, inputs):
        state = inputs["data", "state"][:, 0].contiguous()
        return self.representation.extract_aux_state(state), self.representation.represent(state)

    def get_observations(self):
        actor = self.observation
        if self.actor_scan is not None and not self.encoded_scan:
            actor = self.actor_scan.observation(actor, self.held_scan)
        return TensorDict(dict(actor=actor, critic=self.current_features), batch_size=[len(self.ids)])

    def _advance_history(self):
        # Native noised history is advanced once inside transition().
        pass

    def _compute_commands(self):
        self._rollout_step += 1
        if self.actor_scan is not None and not self.encoded_scan:
            self.held_scan = self.actor_scan.rollout(self.scan_inputs, self.state, self._rollout_step, self.held_scan)

    def _step_extras(self):
        return {"deferred_rewards": True}

    def _wm_step(self, rep_state, aux_state, action, last_action, sim_ctx):
        return self.record_transition(self._advance(action))

    def step_actor(self, action):
        # The PGMT loop consumes the full state in _advance. The generic
        # auxiliary/joint/represented state copies are not used by this path.
        self.record_transition(self._advance(action), represent=False)
        self._compute_commands()
        return self.get_observations()

    def _advance(self, action):
        step = self._rollout_step
        result = self.step_forward(
            self.state,
            self.history,
            self.support,
            self.previous_action,
            action,
            self.observation,
            self.contexts[step + 1],
            self.ids,
            self.proprio_noise[step],
            self.observation_noise[step + 1],
            clearance=self.clearance,
        )
        if self.clearance is not None:
            self.clearance = result[-1]
            result = result[:-1]
        return result

    def record_transition(self, result, *, represent=True):
        successor, history, support, action, features, observation, valid, logits = result
        self.valid = self.valid & valid
        self.critic_features[:, len(self.states)].copy_(features.detach())
        self.current_features = features
        self.states.append(successor)
        self.actions.append(action)
        self.previous_actions.append(self.previous_action)
        self.supports.append(support)
        if logits is not None:
            self.logits.append(logits)
        self.state, self.history, self.support = successor, history, support
        self.previous_action, self.observation = action, observation
        if not represent:
            return
        represented = self.representation.represent(successor)
        return (
            self.representation.extract_aux_state(successor),
            represented,
            self.representation.joint_state(represented),
            None,
            None,
        )

    def evaluate_trajectory(self):
        batch, horizon, ids = len(self.ids), self.horizon, self.ids
        all_states = torch.stack(self.states, 1)
        reward_keys = (
            "ref_position",
            "ref_rotation",
            "ref_body_position",
            "ref_body_rotation",
            "ref_body_velocity",
            "ref_body_angular",
            "ref_velocity",
            "ref_q",
            "ref_qd",
            "ref_contact",
            "ref_valid",
            "level",
            "family",
        )
        context = {key: torch.stack([row[key] for row in self.contexts[1:]], 1).flatten(0, 1) for key in reward_keys}
        if self.analytic_foot is not None:
            context["foot_acceleration_memory"] = self.data["foot_acceleration_memory"][:, 0]
        derivative_valid = self.state.new_ones(batch, horizon)
        derivative_valid[:, 0] = self.data["derivative_valid"][:, 0]
        bodies = self.bodies_forward(all_states.flatten(0, 1), ids[:, None].expand(-1, horizon + 1).flatten())
        reward, survival, means = self.rewards_forward(
            all_states,
            torch.stack(self.actions, 1).flatten(0, 1),
            torch.stack(self.previous_actions, 1).flatten(0, 1),
            torch.stack(self.supports, 1).flatten(),
            context,
            torch.stack([row["ref_body_velocity"] for row in self.contexts[:-1]], 1).flatten(0, 1),
            derivative_valid.flatten(),
            ids,
            bodies,
            torch.stack(self.logits, 1).flatten(0, 1) if self.logits else None,
        )
        result = dict(
            features=self.critic_features,
            terminal_features=self.current_features,
            rewards=reward,
            survival=survival,
            valid=self.valid,
            reward_means=means,
        )
        return self.augment_trajectory(result, all_states, bodies)

    def augment_trajectory(self, result, states, bodies):
        """Extend rewards outside the compiled evaluator, reusing differentiable trajectory FK."""
        return result

    def evaluate_rewards(
        self,
        all_states,
        actions,
        previous_actions,
        supports,
        reward_context,
        reference_velocities,
        derivative_valid,
        ids,
        all_bodies,
        contact_logits=None,
    ):
        """Batched rewards and returns; keep gradients to every imagined step."""
        batch, steps = all_states.shape[:2]
        horizon = steps - 1
        body_rows = [value.reshape(batch, steps, *value.shape[1:]) for value in all_bodies]
        bodies = tuple(value[:, 1:].flatten(0, 1) for value in body_rows)
        previous_bodies = tuple(value[:, :-1].flatten(0, 1) for value in body_rows)
        successor = all_states[:, 1:].flatten(0, 1)
        rewards, _ = self.rewards.evaluate(
            successor,
            all_states[:, :-1].flatten(0, 1),
            actions,
            previous_actions,
            None,
            None,
            None,
            supports,
            reward_context,
            reference_velocities,
            derivative_valid,
            ids[:, None].expand(-1, horizon).flatten(),
            bodies=bodies,
            previous_bodies=previous_bodies,
        )
        rewards, reward_means = self.augment_imagined_rewards(
            rewards, successor, reward_context, ids, horizon, bodies, contact_logits, previous_bodies, derivative_valid
        )
        rewards = rewards.sum(-1).reshape(batch, horizon)
        survival = self.mdp.soft_survival(successor, supports, reward_context, bodies).reshape(batch, horizon)
        return rewards, survival, reward_means

    def augment_imagined_rewards(
        self, rewards, state, context, ids, horizon, bodies, logits, previous_bodies=None, derivative_valid=None
    ):
        rows = ids[:, None].expand(-1, horizon).flatten()
        contact = (
            self.foot_rewards(state, logits.sigmoid(), context["ref_contact"], context["ref_valid"], rows, bodies)
            if self.dynamics.predict_contact
            else state.new_zeros(len(state), len(self.foot_rewards.names))
        )
        terms = [rewards, contact]
        if self.analytic_foot is not None:
            assert previous_bodies is not None
            acceleration = (bodies[2] - previous_bodies[2]) / self.rewards.dt
            analytic, _ = self.analytic_foot.evaluate(
                bodies,
                acceleration,
                derivative_valid,
                rows,
                context["foot_acceleration_memory"],
                horizon,
                contact=logits.sigmoid(),
            )
            terms.append(analytic)
        combined = torch.cat(terms, -1)
        return combined, combined.detach().mean(0)

    def sample_initial_states(self, *, initial_frame_only=False, multiplier=1):
        cfg, wm_cfg = self.options.policy, self.options.world_model
        count = cfg.batch_size * multiplier
        generator = self.sample_generator
        command = self.mdp.command
        ids_all = torch.arange(len(self.xi), device=self.device)
        horizon = max(cfg.horizon, wm_cfg.horizon, *wm_cfg.validation_horizons)
        eligible = wm_cfg.training_ids(ids_all)
        pieces, total = [], 0
        for _ in range(self.options.collection.sampling_attempts):
            ids = eligible[
                torch.randint(
                    len(eligible),
                    (self.options.collection.sampling_oversample * count,),
                    device=self.device,
                    generator=generator,
                )
            ]
            ages = torch.randint(
                len(self.replay_buffer) - horizon + 1, ids.shape, device=self.device, generator=generator
            )
            rows = self.replay_buffer.rows(ages)
            frame, motion = (self.replay_buffer.data[key][rows, ids] for key in ("frame", "motion"))
            valid = frame + horizon + self.mdp.reference_frames < command.label_lengths[motion]
            selected = valid.nonzero().flatten()[: count - total]
            pieces.append((ids[selected], ages[selected]))
            total += len(selected)
            if total == count:
                # The actor imagines its own successors. Eligibility still uses the full window.
                return self.replay_buffer.sequences(
                    torch.cat([part[0] for part in pieces]),
                    1 if initial_frame_only else horizon,
                    generator,
                    ages=torch.cat([part[1] for part in pieces]),
                )
        raise RuntimeError("Insufficient motion windows for the configured actor batch")
