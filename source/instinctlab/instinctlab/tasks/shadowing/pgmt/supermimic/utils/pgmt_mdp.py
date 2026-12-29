"""Closed-loop observations, exogenous motion windows and analytic soft failure."""

import math
import torch
from torch.nn import functional as F

from isaaclab.utils.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat
from isaaclab.utils.noise import UniformNoiseCfg

from instinctlab.tasks.shadowing.pgmt.mdp.terrain_math import corrected_planar_velocity, tolerance_error
from instinctlab.tasks.shadowing.pgmt.models.cross_attention import unpack_terms
from instinctlab.tasks.shadowing.pgmt.tensor_math import quat_apply, quat_apply_inverse, yaw_angle

from ..layouts import TensorLayout
from ..pgmt_sim_context import ordinary


class CollectionGraph:
    """Independent, fixed-size inference graph for one collection operation.

    The learner graphs share a pool and replay in a fixed order. This graph
    runs a variable number of times between updates, so it owns its pool.
    The caller consumes all outputs before the next collection step.
    """

    def __init__(self, fn, warmup):
        self.fn = fn
        self.warmup = warmup
        self.graph = None

    def __call__(self, *inputs):
        if self.warmup > 0:
            self.warmup -= 1
            return self.fn(*inputs)
        if self.graph is None:
            self.inputs = tuple(value.clone() for value in inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.outputs = self.fn(*self.inputs)
            self.graph = graph
        else:
            for target, source in zip(self.inputs, inputs, strict=True):
                if target.shape != source.shape or target.dtype != source.dtype:
                    raise ValueError("Collection graph inputs changed shape or dtype")
                target.copy_(source)
        self.graph.replay()
        return self.outputs


class PGMTMDP:
    value_start = 0
    _collection_fk = None

    def capture_collection_fk(self, warmup):
        self._collection_fk = CollectionGraph(self.rewards.bodies, warmup)

    def __init__(self, rewards, normalizer, dynamics, history_length, reference_frames, softness):
        self.rewards, self.normalizer, self.dynamics = rewards, normalizer, dynamics
        self.command = c = rewards.command
        self.layout = dynamics.representation.layout
        self.state_layout = self.layout.state
        self.history_length, self.reference_frames = history_length, reference_frames
        self.softness = softness
        self.proprio_widths = dict(
            projected_gravity=self.layout.spatial,
            base_ang_vel=self.layout.spatial,
            joint_pos=self.layout.joints,
            joint_vel=self.layout.joints,
            last_action=self.layout.joints,
        )
        self.reference_joint_width = self.layout.joints * reference_frames
        self.proprio_size = sum(self.proprio_widths.values()) * history_length
        self.max_level = c.env.scene.terrain.cfg.terrain_generator.num_rows - 1
        self.family_count = c.stratum_failure.shape[0]
        self.bank = c.motion._all_motion_sequences
        self.heightfield = rewards.heightfield
        self.default_q = c.robot.data.default_joint_pos.torch.clone()
        self.default_qd = c.robot.data.default_joint_vel.torch.clone()
        self.gravity = self.default_q.new_tensor([0, 0, -1])
        commands = c.env.command_manager
        self.reference_q = commands.get_term("joint_pos_ref_command")._default_joint_pos
        self.reference_qd = commands.get_term("joint_vel_ref_command")._default_joint_vel
        self.thresholds = {
            name: c.env.termination_manager.get_term_cfg(name).params["threshold"]
            for name in ("root_height", "root_tilt", "body_error")
        }
        manager = c.env.observation_manager
        self.observation_terms = dict(
            zip(manager._group_obs_term_names["policy"], manager._group_obs_term_cfgs["policy"])
        )
        self.observation_widths = dict(
            joint_pos_ref=self.reference_joint_width,
            joint_vel_ref=self.reference_joint_width,
            motion_orientation=reference_frames * self.layout.spatial * 2,
            motion_height=reference_frames,
            corrected_velocity=reference_frames * self.layout.spatial,
            terrain=len(self.heightfield.local_xy),
        )
        self.observation_layout = TensorLayout((("history", self.proprio_size), *self.observation_widths.items()))
        self.critic_context_width = 1 + 1 + self.family_count + 1
        for name, cfg in self.observation_terms.items():
            if cfg.noise is not None and (not isinstance(cfg.noise, UniformNoiseCfg) or cfg.noise.operation != "add"):
                raise ValueError(f"Imagined observation noise requires additive uniform noise: {name}")
            if cfg.modifiers or cfg.delay_max_lag > 0:
                raise ValueError(f"Imagined observations do not implement modifiers or delay: {name}")

    def process_observation(self, value, name, generator=None):
        cfg = self.observation_terms[name]
        if generator is not None and cfg.noise is not None:
            noise = (
                generator[name]
                if isinstance(generator, dict)
                else torch.rand(value.shape, device=value.device, dtype=value.dtype, generator=generator)
            )
            value = value + cfg.noise.n_min + noise * (cfg.noise.n_max - cfg.noise.n_min)
        if cfg.clip:
            value = value.clamp(*cfg.clip)
        if cfg.scale is not None:
            value = value * cfg.scale
        return value

    def draw_rollout_noise(self, batch, horizon, generator):
        # Keep the shape and order of every Philox draw. Writing each sample
        # directly into the sequence avoids stacking H extra TensorDicts.
        def allocate(steps, widths):
            return {
                name: self.default_q.new_empty(steps, batch, width)
                for name, width in widths.items()
                if self.observation_terms[name].noise is not None
            }

        observation = allocate(horizon + 1, self.observation_widths)
        proprio = allocate(horizon, self.proprio_widths)
        for step in range(horizon + 1):
            if step:
                for value in proprio.values():
                    torch.rand(value.shape[1:], out=value[step - 1], generator=generator)
            for value in observation.values():
                torch.rand(value.shape[1:], out=value[step], generator=generator)
        return proprio, observation

    def placement(self):
        c = self.command
        return dict(
            motion=c.motion_ids.clone(),
            frame=(c.frame_ids - c.label_starts[c.motion_ids]).clone(),
            placement_position=c.offset.clone(),
            placement_rotation=c.rotation.clone(),
            level=c.terrain.level.clone(),
            family=c.terrain.family.clone(),
        )

    def context(self, start, step=0, *, steps=None, features_only=False):
        """Read one window or a run of overlapping windows from the same motion.

        In a rollout only H+F frames are distinct. Keep the time axis strided
        so that the H+1 policy calls can read F-frame views without a copy.
        """
        ids, motion = start["env_id"], start["motion"]
        width = self.reference_frames
        count = width if steps is None else steps + width - 1
        frames = start["frame"][:, None] + step + torch.arange(count, device=ids.device)
        lengths = self.command.label_lengths[motion, None]
        valid = (frames >= 0) & (frames < lengths)
        # Real terminal windows may reach the clip end. Match the reference's final-frame padding.
        frames = torch.minimum(frames.clamp_min(0), lengths - 1)
        # The windows are clamped above. Reuse the motion bank's common
        # frame offsets instead of synchronizing to check each field again.
        rows = self.bank.joint_pos._batch_starts[motion, None] + frames

        def read(name):
            return getattr(self.bank, name)._concatenated_tensor[rows].to(ids.device)

        p, q, v = read("base_pos_w"), read("base_quat_w"), read("base_lin_vel_w")
        joint, joint_velocity = read("joint_pos"), read("joint_vel")
        placement = start["placement_rotation"]
        future_rotation = placement[:, None].expand_as(q)

        def current(x):
            return x[:, 0] if steps is None else x[:, :steps].transpose(0, 1)

        def windows(x):
            return x if steps is None else x.unfold(1, width, 1).movedim(-1, 2).transpose(0, 1)

        def repeat(x):
            return x if steps is None else x.expand(steps, *x.shape)

        offset = torch.cat((start["placement_position"][:, :2], p.new_zeros(len(ids), 1)), -1)
        rotations = quat_mul(future_rotation, q)
        velocities = quat_apply(future_rotation, v)
        delta_q = windows(joint - self.reference_q[ids, None]).flatten(-2)
        delta_qd = windows(joint_velocity - self.reference_qd[ids, None]).flatten(-2)
        result = dict(
            ref_position=quat_apply(repeat(placement), current(p)) + offset,
            ref_rotation=current(rotations),
            window_rotation=windows(rotations),
            window_velocity=windows(velocities),
            ref_clearance=windows(p[..., 2].contiguous()),
            reference_valid=windows(valid).all(-1),
            level=repeat(start["level"]),
            family=repeat(start["family"]),
            phase=current(frames).float() / lengths[:, 0],
        )
        if steps is None and not features_only:
            result["ref_joints"] = torch.cat((delta_q, delta_qd), -1)
        else:
            result.update(window_q=delta_q, window_qd=delta_qd)
        if features_only:
            # Prioritized starts only rank V(s). No reward or contact is evaluated.
            return result

        def read_body(name):
            return getattr(self.bank, name)._concatenated_tensor[current(rows)].to(ids.device)

        body_q = read_body("link_quat_w")
        body_rotation = placement[:, None].expand_as(body_q)
        labels = self.command.label_starts[motion] + current(frames)
        result.update(
            ref_body_position=quat_apply(body_rotation, read_body("link_pos_w") - current(p).unsqueeze(-2)),
            ref_body_rotation=quat_mul(body_rotation, body_q),
            ref_body_velocity=quat_apply(body_rotation, read_body("link_lin_vel_w")),
            ref_body_angular=quat_apply(body_rotation, read_body("link_ang_vel_w")),
            ref_velocity=current(velocities),
            ref_q=current(joint).contiguous(),
            ref_qd=current(joint_velocity).contiguous(),
            ref_contact=self.command.labels[labels].float(),
            ref_valid=self.command.label_valid[labels].float(),
        )
        return result

    def proprioception(self, state, previous_action, ids, generator=None):
        gravity = self.gravity.expand(len(state), -1)
        terms = (
            quat_apply_inverse(state[:, self.state_layout["rotation"]], gravity),
            quat_apply_inverse(
                state[:, self.state_layout["rotation"]], state[:, self.state_layout["angular_velocity"]]
            ),
            state[:, self.state_layout["joint_position"]] - self.default_q[ids],
            state[:, self.state_layout["joint_velocity"]] - self.default_qd[ids],
            previous_action,
        )
        names = ("projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "last_action")
        return torch.cat([self.process_observation(v, k, generator) for k, v in zip(names, terms)], -1)

    def observations(self, state, history, support, context, generator=None):
        rotation = context["window_rotation"]
        inverse = quat_inv(state[:, self.state_layout["rotation"]])[:, None].expand_as(rotation)
        orientation = matrix_from_quat(quat_mul(inverse, rotation))[..., :2].flatten(1)
        heading = yaw_quat(context["ref_rotation"])[:, None].expand_as(rotation)
        target = torch.cat((context["ref_position"][:, :2], context["ref_position"][:, 2:3] + support[:, None]), -1)
        error = (target - state[:, self.state_layout["position"]])[:, None].expand_as(context["window_velocity"])
        correction = corrected_planar_velocity(
            quat_apply_inverse(heading, context["window_velocity"]), quat_apply_inverse(heading, error)
        )
        heights, valid = self.heightfield.local(
            state[:, self.state_layout["position"]], yaw_angle(state[:, self.state_layout["rotation"]])
        )
        # History is already processed once per frame; never add noise to it again.
        joints = (
            context["ref_joints"].split(self.reference_joint_width, -1)
            if "ref_joints" in context
            else (context["window_q"], context["window_qd"])
        )
        values = (
            *joints,
            orientation,
            context["ref_clearance"],
            correction.flatten(1),
            heights,
        )
        names = (
            "joint_pos_ref",
            "joint_vel_ref",
            "motion_orientation",
            "motion_height",
            "corrected_velocity",
            "terrain",
        )
        obs = torch.cat(
            (self.pack_history(history), *[self.process_observation(v, k, generator) for k, v in zip(names, values)]),
            -1,
        )
        return obs, valid

    def value_features(self, state, observation, support, context, xi):
        ground = self.heightfield.query(state[:, self.state_layout["position"]][:, :-1])[0]
        features = self.dynamics.representation.represent(state, ground)
        norm = self.dynamics.input_norm
        features = (features - norm.mean[: self.layout.feature_width]) / norm.std()[: self.layout.feature_width]
        xi = (xi - norm.mean[-xi.shape[-1] :]) / norm.std()[-xi.shape[-1] :]
        return torch.cat(
            (
                self.normalizer(observation)[..., self.value_start :],
                features,
                xi,
                (support - state[:, 2])[:, None],
                context["level"][:, None].float() / self.max_level,
                F.one_hot(context["family"].long(), self.family_count).float(),
                context["phase"][:, None],
            ),
            -1,
        )

    def soft_survival(self, state, support, context, bodies):
        c = self.command
        position = bodies[0]
        delta = yaw_quat(quat_mul(state[:, self.state_layout["rotation"]], quat_inv(context["ref_rotation"])))
        target_root = torch.cat((state[:, :2], context["ref_position"][:, 2:3] + support[:, None]), -1)
        target = target_root[:, None] + quat_apply(
            delta[:, None].expand(-1, position.shape[1], -1), context["ref_body_position"]
        )
        errors = (target - position).norm(dim=-1)
        lower = tolerance_error(
            errors[:, self.rewards.lower_ids],
            context["level"],
            context["family"],
            c.cfg.tolerance_position_m,
            c.cfg.tolerance_alpha if c.cfg.enable_tolerance else 0,
        )
        errors = errors.clone()
        errors[:, self.rewards.lower_ids] = lower
        root, reference = matrix_from_quat(state[:, self.state_layout["rotation"]]), matrix_from_quat(
            context["ref_rotation"]
        )
        tilt_cos = (root[:, 2] * reference[:, 2]).sum(-1)
        height_error = (target_root[:, 2] - state[:, 2]).abs()
        alive = torch.sigmoid((self.thresholds["root_height"] - height_error) / self.softness["height_m"])
        alive = alive * torch.sigmoid((tilt_cos - math.cos(self.thresholds["root_tilt"])) / self.softness["tilt_cos"])
        return alive * torch.sigmoid((self.thresholds["body_error"] - errors.amax(-1)) / self.softness["body_m"])

    def pack_history(self, history):
        return torch.cat([term.flatten(1) for term in history.split(tuple(self.proprio_widths.values()), -1)], -1)

    def raw_history(self, observation):
        return unpack_terms(
            observation[:, : self.proprio_size], tuple(self.proprio_widths.values()), self.history_length
        )

    def capture_transition(self, foot_rewards, analytic_foot, ids, dt, *, compact=False):
        native = self.command.env
        command = self.command
        if compact:
            # These labels are consumed before reset. Replay keeps level/family
            # and regenerates all remaining targets from placement and frame.
            terminal = dict(
                ref_ref_contact=command.reference_contacts.float(),
                ref_ref_valid=command.reference_contact_valid.float(),
                ref_level=ordinary(command.terrain.level),
                ref_family=ordinary(command.terrain.family),
            )
        else:
            terminal = {"ref_" + key: ordinary(value) for key, value in self.rewards.context().items()}
        terminal.update(
            next_state=ordinary(self.rewards.state()),
            next_contact=ordinary(command.contacts.contact.float()),
            next_support=ordinary(command.terrain.support_z),
            derivative_valid=ordinary(command.contacts.valid_derivative.float()),
            action=ordinary(native.action_manager.action),
        )
        return terminal, capture_real_rewards(
            self.rewards, foot_rewards, analytic_foot, ids, dt, terminal, self._collection_fk
        )


def capture_real_rewards(rewards, foot_rewards, analytic_foot, ids, dt, terminal, collection_fk=None):
    """Use the same weighted pre-reset reward terms for PPO and SuperMimic logging."""
    native, command = rewards.env, rewards.command
    terminal["native_reward"] = ordinary(native.reward_terms(rewards.terms, dt))
    bodies = None
    if analytic_foot is not None or (collection_fk is not None and foot_rewards.cfg["enabled"]):
        bodies = (collection_fk or rewards.bodies)(terminal["next_state"], ids)
    terminal["native_foot_reward"] = ordinary(
        foot_rewards(
            terminal["next_state"],
            terminal["next_contact"].index_select(1, rewards.foot_ids),
            terminal["ref_ref_contact"],
            terminal["ref_ref_valid"],
            ids,
            bodies=bodies,
        )
    )
    episode_terms = [terminal["native_reward"], terminal["native_foot_reward"]]
    if analytic_foot is not None:
        analytic_foot.memory.mul_(terminal["derivative_valid"])
        terminal["foot_acceleration_memory"] = analytic_foot.memory.clone()
        terms, memory = analytic_foot.evaluate(
            bodies,
            command.contacts.acceleration,
            terminal["derivative_valid"],
            ids,
            analytic_foot.memory,
            1,
            contact=terminal["next_contact"].index_select(1, rewards.foot_ids),
            hard=True,
        )
        terminal["native_analytic_reward"] = ordinary(terms)
        analytic_foot.memory.copy_(memory)
        analytic_foot.memory[native.reset_buf.bool()] = 0
        episode_terms.append(terminal["native_analytic_reward"])
    return torch.cat(episode_terms, -1)
