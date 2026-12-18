"""Task-local replay supervision and online predictor/SM update boundaries."""

import torch
from pathlib import Path

from isaaclab.utils.math import matrix_from_quat, yaw_quat

from instinctlab.tasks.shadowing.pgmt.episode_rewards import EpisodeRewards
from instinctlab.tasks.shadowing.pgmt.supermimic.envs.pgmt_world_model_env import PGMTWorldModelEnv
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_policy_learner import PGMTActorCriticPolicyLearner
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_sim_context import ordinary
from instinctlab.tasks.shadowing.pgmt.supermimic.runners import pgmt_checkpoint
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_runner import PGMTSuperMimicRunner
from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_logger import PGMTLogger

from .config import WALK_RUN
from .guidance import OnlineFootholdGuidance
from .labels import first_contact_labels


class SSRPolicyLearner(PGMTActorCriticPolicyLearner):
    """Keep compiled model functions, with host-scheduled SSR backward/updates.

    The full SSR backward did not pass whole-update CUDA Graph validation.
    WM capture is independent and remains enabled by the shared recipe.
    """

    def _capture(self, fn, state):
        return fn


class SSRWorldModelEnv(PGMTWorldModelEnv):
    def augment_trajectory(self, result, states, bodies):
        if self.guidance.cfg["weight"] == 0:
            result["reward_means"] = torch.cat((result["reward_means"], states.new_zeros(1)))
            return result
        batch, horizon = len(self.ids), self.horizon
        s0 = states[:, :-1].flatten(0, 1)
        body_rows = tuple(value.reshape(batch, horizon + 1, *value.shape[1:]) for value in bodies)
        current_bodies = tuple(value[:, :-1].flatten(0, 1) for value in body_rows)
        next_bodies = tuple(value[:, 1:].flatten(0, 1) for value in body_rows)
        actions = torch.stack(self.actions, 1).flatten(0, 1)
        previous = torch.stack(self.previous_actions, 1).flatten(0, 1)
        context = {
            key: torch.stack([row[key] for row in self.contexts[:-1]], 1).flatten(0, 1)
            for key in ("ref_q", "ref_qd", "ref_velocity", "family")
        }
        ids = self.ids[:, None].expand(-1, horizon).flatten()
        contacts = torch.stack(self.logits, 1).flatten(0, 1).sigmoid()
        extras = []
        for start in range(0, len(s0), self.ssr_imagination_batch_size):
            sl = slice(start, start + self.ssr_imagination_batch_size)
            ctx = {k: v[sl] for k, v in context.items()}
            x = self.guidance.features(
                s0[sl], actions[sl], previous[sl], ctx, ids[sl], bodies=tuple(value[sl] for value in current_bodies)
            )
            extras.append(
                self.guidance.score(x, s0[sl], tuple(value[sl] for value in next_bodies), contacts[sl], ctx["family"])
            )
        extra = torch.cat(extras).reshape(batch, horizon)
        result["rewards"] = result["rewards"] + extra
        result["reward_means"] = torch.cat((result["reward_means"], extra.detach().mean().reshape(1)))
        return result


class SSRLogger(PGMTLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ssr_episode = EpisodeRewards(
            self.env.num_envs, ("ssr_foothold",), 1, self.native.max_episode_length_s, self.device
        )

    def metrics(self, replay, last_steps, imagined_means):
        result = super().metrics(replay, last_steps, imagined_means[:-1])
        rows = replay.rows(torch.arange(len(replay) - last_steps, len(replay), device=self.device))
        real = float(replay.data["native_ssr_reward"][rows].mean())
        imagined = float(imagined_means[-1])
        result.update({"RealReward/ssr_foothold": real, "ImaginedReward/ssr_foothold": imagined})
        result["RealReward/total"] += real
        result["ImaginedReward/total"] += imagined
        episode = self.ssr_episode.take()
        if "Episode_Reward/ssr_foothold" in episode:
            result["Episode_Reward/ssr_foothold"] = episode["Episode_Reward/ssr_foothold"]
            if "Episode_Reward/total" in result:
                result["Episode_Reward/total"] += episode["Episode_Reward/ssr_foothold"]
        return result


class SSRRunner(PGMTSuperMimicRunner):
    # Only SSR v3 has been enabled for distributed training.
    supports_distributed = False
    imagination_type = SSRWorldModelEnv
    policy_learner_type = SSRPolicyLearner

    def __init__(self, *args, **kwargs):
        self.pre_contact = None
        self._ssr_feature_cache = None
        self._ssr_feature_step = 0
        super().__init__(*args, **kwargs)
        files = [Path(p).name.removesuffix(".named.npz") for p in self.command.motion._all_motion_files]
        expected = getattr(self, "expected_motions", WALK_RUN)  # Subclasses may use another manifest.
        if expected is not None and set(files) != set(expected):
            raise ValueError(f"Expected exactly the walk/run corpus, found {files}")
        self.motion_files = files

    def _init_policy(self):
        super()._init_policy()
        self.guidance = OnlineFootholdGuidance(
            self.rewards, self.analytic_foot.grid, self.train_cfg["ssr"], self.train_cfg["seed"] + 17017
        )
        ids = torch.arange(self.env.num_envs, device=self.device)
        with torch.no_grad():
            state = self.rewards.state()
            previous = self.env.unwrapped.action_manager.action
            x = self.guidance.features(state, previous, previous, self.rewards.context(), ids)
        self.guidance.initialize(x.shape[-1], self.device)
        self.wm_env.guidance = self.guidance
        self.wm_env.ssr_imagination_batch_size = self.train_cfg["ssr_imagination_batch_size"]
        if self.wm_env.ssr_imagination_batch_size < 1:
            raise ValueError("SSR imagination batch size must be positive")
        self.ssr_generator = self.generators["ssr"] = torch.Generator(device=self.device).manual_seed(
            self.train_cfg["seed"] + self.rank + 19001
        )

    def _build_logger(self, **kwargs):
        return SSRLogger(self.env, self.mdp, self.foot_rewards, self.analytic_foot, self.log_root, **kwargs)

    def _step_and_store(self, actions, curr_states, actor_td=None, extra_fields=None):
        ids = torch.arange(self.env.num_envs, device=self.device)
        fields = dict(extra_fields or {})
        features = ordinary(
            self.guidance.features(curr_states, actions, fields["previous_action"], self.rewards.context(), ids)
        )
        self.pre_contact = (ordinary(curr_states), features)
        result = super()._step_and_store(actions, curr_states, actor_td, fields)
        history = min(self.replay_buffer.capacity, self.train_cfg["ssr"]["label_steps"])
        if history > 1:
            if self._ssr_feature_cache is None:
                with torch.inference_mode(False):
                    self._ssr_feature_cache = features.new_empty((history, *features.shape))
            self._ssr_feature_cache[self._ssr_feature_step % history].copy_(features)
            self._ssr_feature_step += 1
        return result

    def _capture_transition(self, dt):
        super()._capture_transition(dt)
        state, features = self.pre_contact
        bodies = self.rewards.bodies(self.terminal["next_state"], self.ids)
        self.terminal["ssr_foot1"] = ordinary(self.guidance.centers(bodies))
        extra = self.guidance.score(
            features,
            state,
            bodies,
            self.terminal["next_contact"][:, self.command.foot_ids],
            self.terminal["ref_family"],
        )
        self.terminal["native_ssr_reward"] = ordinary(extra[:, None])
        self.logger.ssr_episode.add(extra[:, None], self.env.unwrapped.reset_buf.bool())

    def refresh_predictor(self):
        count = min(len(self.replay_buffer), self.train_cfg["ssr"]["label_steps"])
        if count < 2:
            return
        offsets = torch.arange(-count, 0, device=self.device)
        rows = self.replay_buffer.rows(len(self.replay_buffer) + offsets)
        data = {
            k: v[rows]
            for k, v in self.replay_buffer.data.items()
            if k in ("state", "contact", "next_contact", "done", "ssr_foot1")
        }
        # The main replay limits reads after a reset. The feature cursor stays monotonic
        # because the two buffers may have different, non-divisible capacities.
        features = self._ssr_feature_cache[(self._ssr_feature_step + offsets) % len(self._ssr_feature_cache)]
        state = data["state"]
        heading = matrix_from_quat(yaw_quat(state[..., 3:7]))[..., :2, :2]
        target, valid = first_contact_labels(
            state[..., :3],
            heading,
            data["ssr_foot1"],
            data["contact"][..., self.command.foot_ids],
            data["next_contact"][..., self.command.foot_ids],
            data["done"],
            self.train_cfg["ssr"]["max_contact_steps"],
        )
        stride = self.train_cfg["ssr"].get("holdout_stride", self.options.world_model.holdout_stride)
        if stride < 2:
            raise ValueError("SSR requires disjoint training and validation environments")
        holdout = torch.arange(self.env.num_envs, device=self.device) % stride == 0
        self.guidance.fit(features.detach(), target, valid, holdout, self.ssr_generator)

    def _update_policy(self, train_actor):
        if self.learner_round % self.train_cfg["ssr"]["refresh_interval"] == 0:
            self.refresh_predictor()
        versions = [p._version for p in self.guidance.model.parameters()]
        result = super()._update_policy(train_actor)
        if versions != [p._version for p in self.guidance.model.parameters()] or any(
            p.grad is not None for p in self.guidance.model.parameters()
        ):
            raise AssertionError("SM actor update changed the supervised predictor")
        result.update(self.guidance.metrics)
        return result

    def checkpoint_extra_contract(self):
        return {"ssr": self.train_cfg["ssr"]}

    def _finish_flat_warmup(self):
        was_flat = self.command.flat_warmup_active
        super()._finish_flat_warmup()
        if was_flat and not self.command.flat_warmup_active:
            self.logger.ssr_episode.running.zero_()

    def save(self, path):
        extra = {}
        if self.rank == 0:
            extra["online_ssr"] = dict(
                execution=dict(
                    imagination_batch_size=self.wm_env.ssr_imagination_batch_size, shared_trajectory_fk=True
                ),
                model=self.guidance.model.state_dict(),
                optimizer=self.guidance.optimizer.state_dict(),
                active=float(self.guidance.active),
                updates=self.guidance.updates,
                normalized=self.guidance.normalized,
                generator=self.ssr_generator.get_state(),
            )
        pgmt_checkpoint.save(self, path, **extra)

    def load(self, path):
        saved = pgmt_checkpoint.load(self, path)["online_ssr"]
        self.logger.ssr_episode.running.zero_()
        self.guidance.model.load_state_dict(saved["model"], strict=True)
        self.guidance.optimizer.load_state_dict(saved["optimizer"])
        self.guidance.active.fill_(saved["active"])
        self.guidance.updates, self.guidance.normalized = saved["updates"], saved["normalized"]
        if self.world_size == 1:
            # Old single-GPU checkpoints did not record this in the common RNG dictionary.
            self.ssr_generator.set_state(saved["generator"].cpu())

    def initialize_filtered_experiment(self, checkpoint):
        """Explicit changed-data warm start; reset sampler/replay, preserve learned models and clocks."""
        saved = torch.load(checkpoint, map_location=self.device, weights_only=True)["supermimic"]
        self.policy_learner.load_state_dict(saved["policy"])
        self.world_model_learner.load_state_dict(saved["world_model"])
        self.world_model_learner.frozen_validation = None  # Old holdout contains other motion IDs/env IDs.
        for name, state in saved["normalizers"].items():
            self.normalizers[name].load_state_dict(state)
        self.current_learning_iteration, self.learner_round = saved["iteration"], saved["learner_round"]
        self.warmup_complete, self.normalize_during_warmup = True, False
        self.replay_buffer.clear()
        self.logger.episode_rewards.running.zero_()
        self.logger.ssr_episode.running.zero_()
