"""IsaacLab/Newton task specialization of the copied SuperMimic runner."""

import copy
import torch
from pathlib import Path
from tensordict import TensorDict

from instinct_rl.modules.normalizer import EmpiricalNormalization
from instinct_rl.utils.utils import get_subobs_size

from isaaclab.utils import string_to_callable

from instinctlab.tasks.shadowing.pgmt.analytic_foot_rewards import AnalyticFootRewards
from instinctlab.tasks.shadowing.pgmt.foot_rewards import FootContactRewards
from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField

from ..actor_elevation_map import ActorElevationMap
from ..actor_height_scan import ActorHeightScan, actor_scan_pose
from ..config import from_dict
from ..envs.pgmt_world_model_env import PGMTWorldModelEnv
from ..horizontal_push import HorizontalPush
from ..layouts import RobotLayout
from ..learners.pgmt_learner_utils import compile_function, set_learning_rate
from ..learners.pgmt_policy_learner import PGMTActorCriticPolicyLearner
from ..learners.pgmt_wm_learner import PGMTWorldModelLearner
from ..pgmt_models import PGMTDynamics, PGMTPolicy, PolicyNormalizer, Value, initialize_shared_dynamics
from ..pgmt_replay_buffer import PGMTReplayBuffer
from ..pgmt_representation import REPRESENTATIONS
from ..pgmt_sim_context import PGMTSimContext, ordinary
from ..utils.pgmt_logger import PGMTLogger
from ..utils.pgmt_mdp import PGMTMDP
from ..utils.pgmt_rewards import AnalyticRewards
from ..utils.pgmt_terrain import BilinearTerrain
from . import pgmt_checkpoint
from .supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg, WorldModel


class PGMTSuperMimicRunner(SuperMimicRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.train_cfg = train_cfg
        self.options = from_dict(train_cfg["supermimic"])
        self.log_root = None if log_dir is None else Path(log_dir)
        self.device = torch.device(device)
        self.generators = {
            name: torch.Generator(device=self.device).manual_seed(train_cfg["seed"] + getattr(self.options.seeds, name))
            for name in ("replay", "actor", "collection", "critic", "observation", "gradient")
        }
        self.current_learning_iteration = self.learner_round = self.collection_steps = 0
        self.step_accumulator = 0.0
        self.warmup_complete = False
        self.normalize_during_warmup = self.options.collection.update_normalizer_during_warmup
        self.latest_metrics, self.terminal = {}, {}
        self._actor_scan = self._actor_scan_pose = None
        self._actor_scan_phase = self._actor_scan_noise = None
        self._actor_scan_zero_mask = None
        self._actor_scan_delay = None
        self._actor_elevation_offset = None
        self._other_flat_noise_episode = None
        cfg = SuperMimicRunnerCfg(
            max_iterations=train_cfg["max_iterations"],
            save_interval=train_cfg["save_interval"],
            run_name=train_cfg["run_name"],
            history_length=self.options.collection.history_length,
        )
        self.horizontal_push = None
        push_cfg = train_cfg.get("horizontal_push")
        if push_cfg and push_cfg["max_delta_speed"] != 0:
            generator = torch.Generator(device=self.device).manual_seed(train_cfg["seed"] + 1_000_003)
            self.generators["horizontal_push"] = generator
            self.horizontal_push = HorizontalPush(push_cfg, env.unwrapped.step_dt, env.num_envs, self.device, generator)
        super().__init__(env, cfg, task_id="PGMT", device=self.device)
        self.ids = torch.arange(env.num_envs, device=self.device)
        self.observation, _ = env.get_observations()
        self.env.unwrapped.add_transition_observer(self._capture_transition)
        if train_cfg.get("initialize_checkpoint"):
            pgmt_checkpoint.initialize_legacy_weights(self, train_cfg["initialize_checkpoint"])

    policy_type = PGMTPolicy
    imagination_type = PGMTWorldModelEnv
    policy_learner_type = PGMTActorCriticPolicyLearner
    _policy_normalizer = staticmethod(PolicyNormalizer)
    _create_dynamics = staticmethod(PGMTDynamics)

    def _collection_fields(self):
        return {}

    def _build_world_model(self):
        env, cfg, options, device = self.env, self.train_cfg, self.options, self.device
        native = env.unwrapped
        scan = native.cfg.height_scan
        scan_width = 1
        for size in scan["size"]:
            scan_width *= round(size / scan["spacing"]) + 1
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(cfg["seed"])
            policy_cfg = copy.deepcopy(cfg["policy"])
            actor_type = string_to_callable(policy_cfg.pop("class_name"))
            actor = actor_type(env.num_actions, **policy_cfg).to(device)
            normalizers = {}
            for group, values in cfg["normalizers"].items():
                values = {key: value for key, value in values.items() if key != "class_name"}
                shape = get_subobs_size(env.get_obs_format()[group])
                normalizer = (
                    self._policy_normalizer(shape, scan_width, **values)
                    if group == "policy"
                    else EmpiricalNormalization(shape, **values)
                )
                normalizers[group] = normalizer.to(device).eval()
            env.reset()
        layout = RobotLayout(env.num_actions)
        command = native.command_manager.get_term("motion")
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(cfg["seed"] + options.seeds.world_model)
            field = (
                native.pgmt_heightfield
                if hasattr(native, "pgmt_heightfield")
                else HeightField.from_context(command.terrain, native.cfg.heightfield_resolution)
            )
            terrain = BilinearTerrain(field.to(device))
            rewards = AnalyticRewards(native, field)
            sim_context = PGMTSimContext(native)
            context = sim_context.read(native)
            representation = REPRESENTATIONS[options.representation.kind](
                layout, options.representation, native.step_dt, native.cfg.decimation, rewards.root_com[0]
            ).to(device)
            self.actor, self.normalizers = actor, normalizers
            dynamics = self._create_dynamics(
                representation,
                terrain,
                options.dynamics,
                context.shape[-1],
                command.foot_ids,
                scan_width,
                options.execution,
            ).to(device)
        self.actor, self.normalizers, self.terrain, self.rewards = actor, normalizers, terrain, rewards
        self.context, self.command = context, command
        object.__setattr__(representation, "terrain", terrain)
        initialize_shared_dynamics(dynamics, cfg["seed"] + options.seeds.world_model, native.cfg.decimation)
        return WorldModel(representation, dynamics, sim_context, command.reference.cfg.num_frames, env.num_actions)

    def _build_replay_buffer(self):
        return PGMTReplayBuffer(self.options.collection.replay_steps, self.options.collection.history_length)

    def _build_wm_learner(self):
        return PGMTWorldModelLearner(
            self._dynamics, self.context, self.options.world_model, self.options.wm_optimizer, self.options.execution
        )

    def _init_policy(self):
        env, cfg, options, device = self.env, self.train_cfg, self.options, self.device
        native, actor, normalizers = env.unwrapped, self.actor, self.normalizers
        rewards, context, command, layout = self.rewards, self.context, self.command, self._representation.layout
        dynamics = self._dynamics
        policy = self.policy_type(actor, normalizers["policy"], options.execution)
        reference_frames = command.reference.cfg.num_frames
        mdp = PGMTMDP(
            rewards,
            normalizers["policy"],
            dynamics,
            options.collection.history_length,
            reference_frames,
            cfg["termination_softness"],
            cfg.get("progress_reward"),
        )
        width = mdp.observation_layout.width + layout.feature_width + context.shape[-1] + mdp.critic_context_width
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(cfg["seed"] + options.seeds.value)
            value = Value(width, options.policy.critic_hidden).to(device)
        foot_rewards = FootContactRewards(rewards, cfg["foot_contact"])
        analytic_foot = AnalyticFootRewards(rewards, cfg["analytic_foot"]) if cfg["analytic_foot"]["enabled"] else None
        needs_contact = (
            cfg["foot_contact"]["enabled"] or analytic_foot is not None or "auxiliary/turn_contact" in rewards.terms
        )
        if needs_contact and not options.dynamics.predict_contact:
            raise ValueError("Enabled contact rewards require the foot probability head")
        self.policy, self.mdp, self.value = policy, mdp, value
        self.foot_rewards, self.analytic_foot = foot_rewards, analytic_foot
        scan_hz = cfg.get("actor_height_scan_hz")
        scan_noise = cfg.get("actor_height_scan_noise_std_m", 0.0)
        random_scan_phase = cfg.get("actor_height_scan_random_phase", False)
        flat_zero_probability = cfg.get("actor_height_scan_flat_zero_probability", 0.0)
        scan_delay = cfg.get("actor_height_scan_delay_range_ms")
        elevation_cfg = cfg.get("actor_elevation_map", {})
        elevation_enabled = elevation_cfg.get("enabled", False)
        randomized_scan = scan_noise or random_scan_phase or flat_zero_probability
        if scan_hz is None and (randomized_scan or scan_delay is not None or elevation_enabled):
            raise ValueError("Actor heightscan randomization requires a refresh frequency")
        self.actor_height_scan = (
            ActorHeightScan(
                scan_hz,
                native.step_dt,
                mdp.observation_layout["terrain"],
                scan_noise,
                random_scan_phase,
                flat_zero_probability,
                scan_delay,
            )
            if scan_hz is not None
            else None
        )
        if self.actor_height_scan is not None and mdp.observation_terms["terrain"].noise is not None:
            raise ValueError("Actor heightscan replay requires a deterministic terrain observation")
        self.actor_elevation_map = (
            ActorElevationMap(mdp, elevation_cfg, options.execution.compile != "none") if elevation_enabled else None
        )
        self.wm_env = self.imagination_type(
            dynamics,
            mdp,
            context,
            self.replay_buffer,
            foot_rewards,
            analytic_foot,
            options,
            actor_height_scan=self.actor_height_scan,
        )
        self.wm_env.sample_generator = self.generators["actor"]
        if randomized_scan:
            self.generators["actor_height_scan"] = torch.Generator(device=device).manual_seed(cfg["seed"] + 1_000_000)
            self.wm_env.actor_scan_generator = self.generators["actor_height_scan"]
        if scan_delay is not None:
            self.generators["actor_height_scan_delay"] = torch.Generator(device=device).manual_seed(
                cfg["seed"] + 1_000_001
            )
            self.wm_env.actor_scan_delay_generator = self.generators["actor_height_scan_delay"]
        if elevation_enabled:
            self.generators["actor_elevation_map"] = torch.Generator(device=device).manual_seed(cfg["seed"] + 1_000_002)
            self.wm_env.actor_elevation_map = self.actor_elevation_map
            self.wm_env.actor_elevation_generator = self.generators["actor_elevation_map"]
        self.policy_learner = self.policy_learner_type(
            policy,
            value,
            self.wm_env,
            options.policy,
            options.actor_optimizer,
            options.critic_optimizer,
            options.execution,
            self.generators["critic"],
            self.generators["gradient"],
        )
        if options.execution.compile != "none":
            policy.network.action_from_inputs = compile_function(policy.network.action_from_inputs, True)
            self._compile_dynamics(dynamics)

    def _compile_dynamics(self, dynamics):
        dynamics.predict_delta = compile_function(dynamics.predict_delta, True)

    def checkpoint_extra_contract(self):
        progress = self.train_cfg.get("progress_reward")
        contract = {"progress_reward": progress} if progress and progress.get("enabled") else {}
        gain = self.mdp.command.cfg.velocity_correction_gain
        if self.command.cfg.shuffle_half_xy_correction:
            contract["shuffle_half_xy_correction"] = True
        if gain != 1.0:
            contract["velocity_correction_gain"] = gain
        if self.horizontal_push is not None:
            contract["horizontal_push"] = dict(self.train_cfg["horizontal_push"])
        if self.actor_height_scan is not None:
            contract["actor_height_scan_hz"] = self.train_cfg["actor_height_scan_hz"]
            contract["actor_height_scan_period_steps"] = self.actor_height_scan.period
            if self.actor_height_scan.noise_std_m:
                contract["actor_height_scan_noise_std_m"] = self.actor_height_scan.noise_std_m
            if self.actor_height_scan.random_phase:
                contract["actor_height_scan_random_phase"] = True
            if self.actor_height_scan.flat_zero_probability:
                contract["actor_height_scan_flat_zero_probability"] = self.actor_height_scan.flat_zero_probability
            if self.actor_height_scan.delay_range_ms is not None:
                contract["actor_height_scan_delay_range_ms"] = self.actor_height_scan.delay_range_ms
            if self.actor_elevation_map is not None:
                elevation = dict(self.train_cfg["actor_elevation_map"])
                if not self.actor_elevation_map.standing_noise_m:
                    elevation.pop("standing_noise_m", None)
                if not self.actor_elevation_map.flat_turn_noise_m:
                    elevation.pop("flat_turn_noise_m", None)
                    elevation.pop("flat_turn_noise_probability", None)
                if not self.actor_elevation_map.other_flat_episode_probability:
                    elevation.pop("other_flat_episode_probability", None)
                if not self.actor_elevation_map.foot_noise_m:
                    elevation.pop("standing_foot_radius_m", None)
                if not self.actor_elevation_map.side_noise_m:
                    elevation.pop("side_noise_m", None)
                    elevation.pop("center_half_width_m", None)
                if not self.actor_elevation_map.flat_noise_m:
                    elevation.pop("flat_noise_m", None)
                contract["actor_elevation_map"] = elevation
        return contract

    def _build_logger(self, **kwargs):
        return PGMTLogger(self.env, self.mdp, self.foot_rewards, self.analytic_foot, self.log_root, **kwargs)

    def _motion_times(self):
        return self.command.frame_ids.clone()

    def _capture_transition(self, dt):
        self.terminal, terms = self.mdp.capture_transition(self.foot_rewards, self.analytic_foot, self.ids, dt)
        native = self.env.unwrapped
        self.logger.episode_rewards.add(terms, native.reset_buf.bool())
        if self.mdp.progress is None:
            return None
        groups = native.reward_manager.active_terms
        values = self.terminal["native_reward"].split([len(names) for names in groups.values()], dim=-1)
        rewards = {name: value.sum(-1) for name, value in zip(groups, values, strict=True)}
        rewards["auxiliary"] += terms[:, self.terminal["native_reward"].shape[-1] :].sum(-1)
        return rewards

    def _post_step_fields(self, dones, extras):
        if self.command.terrain.has_stair_lanes:
            self.terminal["terrain_sample_fault"] = ordinary(self.command.terrain.sample_fault)
        return dict(
            self.terminal, done=ordinary(dones.bool()), failure=ordinary(self.env.unwrapped.reset_terminated.bool())
        )

    def _collection_actor_observation(self, state, record):
        sampler = self.actor_height_scan
        if sampler is None:
            return self.observation
        step = record["episode_step"]
        scan = self.observation[:, sampler.section]
        accept = True
        if self.actor_elevation_map is not None:
            scan, pose, accept = self._collect_actor_elevation_map(state, step, record)
        else:
            pose = actor_scan_pose(state, self.mdp.state_layout)
        phase, noise = 0, None
        if sampler.random_phase:
            draw = torch.randint(
                sampler.period, step.shape, device=step.device, generator=self.generators["actor_height_scan"]
            )
            self._actor_scan_phase = (
                draw if self._actor_scan_phase is None else torch.where(step == 0, draw, self._actor_scan_phase)
            )
            phase = self._actor_scan_phase
            record["actor_scan_phase"] = ordinary(phase.to(torch.int32))
        if sampler.noise_std_m:
            noise = sampler.draw_noise(scan.shape, scan.device, self.generators["actor_height_scan"])
        if sampler.delay_range_ms is not None:
            self._actor_scan = self._collect_delayed_actor_scan(sampler, scan, pose, noise, step, phase, accept, record)
        else:
            if noise is not None:
                self._actor_scan_noise = (
                    noise
                    if self._actor_scan_noise is None
                    else sampler.hold(self._actor_scan_noise, noise, step, phase, accept)
                )
                record["actor_scan_noise"] = ordinary(self._actor_scan_noise)
            scan = sampler.add_noise(scan, noise)
            if self._actor_scan is None:
                self._actor_scan, self._actor_scan_pose = scan, pose
            else:
                self._actor_scan = sampler.hold(self._actor_scan, scan, step, phase, accept)
                self._actor_scan_pose = sampler.hold(self._actor_scan_pose, pose, step, phase, accept)
            record["actor_scan_pose"] = ordinary(self._actor_scan_pose)
        if sampler.flat_zero_probability:
            self._actor_scan_zero_mask = sampler.flat_zero_mask(
                self._actor_scan_zero_mask, record["family"], step, self.generators["actor_height_scan"]
            )
            record["actor_scan_zero_mask"] = ordinary(self._actor_scan_zero_mask)
        keep_cells = self.actor_elevation_map.keep_cells if self.actor_elevation_map is not None else None
        return sampler.observation(self.observation, self._actor_scan, self._actor_scan_zero_mask, keep_cells)

    def _collect_actor_elevation_map(self, state, step, record):
        elevation = self.actor_elevation_map
        generator = self.generators["actor_elevation_map"]
        offset = elevation.draw_offset(step.shape, step.device, generator)
        self._actor_elevation_offset = (
            offset
            if self._actor_elevation_offset is None
            else torch.where(step == 0, offset, self._actor_elevation_offset)
        )
        record["actor_elevation_offset"] = ordinary(self._actor_elevation_offset)
        seed = elevation.draw_seed(step.shape, step.device, generator)
        if elevation.other_flat_episode_probability:
            selected = elevation.uniform(seed, -2) < elevation.other_flat_episode_probability
            self._other_flat_noise_episode = (
                selected
                if self._other_flat_noise_episode is None
                else torch.where(step == 0, selected, self._other_flat_noise_episode)
            )
            record["other_flat_noise_episode"] = ordinary(self._other_flat_noise_episode)
        pose = elevation.capture_pose(
            state,
            seed,
            record["motion"],
            record["family"],
            self._other_flat_noise_episode if elevation.other_flat_episode_probability else False,
        )
        scan, _ = elevation.sample(pose, self._actor_elevation_offset)
        return scan, pose, elevation.accept(seed)

    def _collect_delayed_actor_scan(self, sampler, scan, pose, noise, step, phase, accept, record):
        delay = sampler.draw_delay(step.shape, step.device, self.generators["actor_height_scan_delay"])
        frame = torch.cat((pose, scan) if noise is None else (pose, scan, noise), dim=-1)
        self._actor_scan_delay = sampler.advance_delay(self._actor_scan_delay, frame, step, delay, phase, accept)
        frames, arrivals = self._actor_scan_delay
        pose_width = pose.shape[-1]
        record["actor_scan_delay_poses"] = ordinary(frames[..., :pose_width])
        record["actor_scan_arrivals"] = ordinary(arrivals)
        end = pose_width + scan.shape[-1]
        if noise is not None:
            record["actor_scan_delay_noise"] = ordinary(frames[..., end:].to(noise.dtype))
            noise = frames[:, 0, end:]
        return sampler.add_noise(frames[:, 0, pose_width:end], noise)

    @torch.inference_mode()
    def step(self):
        native = self.env.unwrapped
        if not self.warmup_complete and self.normalize_during_warmup:
            self.policy.normalizer.update(self.observation)
        state = ordinary(self.rewards.state())
        record = dict(
            contact=ordinary(self.command.contacts.contact.float()),
            previous_action=ordinary(native.action_manager.action),
            support=ordinary(self.command.terrain.support_z),
            previous_ref_velocity=ordinary(self.command.contacts.previous_ref_velocity),
            history=ordinary(self.mdp.raw_history(self.observation)),
            episode_step=ordinary(native.episode_length_buf),
            **self.mdp.record_progress(state),
            **{key: ordinary(value) for key, value in self.mdp.placement().items()},
        )
        noise = (
            torch.randn(
                self.env.num_envs, self.env.num_actions, device=self.device, generator=self.generators["collection"]
            )
            * self.options.collection.action_noise
        )
        record.update(self._collection_fields())
        record["action_noise"] = ordinary(noise)
        action = self.policy.collect(self._collection_actor_observation(state, record)) + noise
        if self.horizontal_push is not None:
            record["push_applied"] = ordinary(self.horizontal_push.apply(native.scene["robot"], record["episode_step"]))
        self.observation, reward, done, info = self._step_and_store(action, state, extra_fields=record)
        self._step_metrics = {key: ordinary(value) for key, value in info["step"].items()}
        logged = reward.sum(-1) if self.mdp.progress is not None else self.terminal["native_reward"].sum(-1)
        self.logger.process_env_step(logged, done.bool(), info)
        return self.env.num_envs

    def _finish_collection(self):
        self.policy.finish_collection()

    def _updates_this_iteration(self):
        return 1

    def _steps_this_iteration(self):
        self.step_accumulator += self.options.collection.steps_per_update
        steps = int(self.step_accumulator)
        self.step_accumulator -= steps
        return steps

    def _before_iteration(self, train_actor):
        self._actor_updates_before_collection = self.policy_learner.actor_updates
        self._finish_flat_warmup()
        self.command.stair_counts.zero_()
        self.foot_rewards.set_updates(self.policy_learner.actor_updates)
        gate = (
            min(1.0, (self.policy_learner.actor_updates + 1) / self.train_cfg["terrain_gate_ramp"])
            if self.warmup_complete
            else 0.0
        )
        self.policy.network.eval()
        self.policy.network.terrain_gate.fill_(gate)
        self.command.metrics["terrain_gate"][:] = gate
        result = self.update_learning_rates()
        return {"Train/" + name + "_learning_rate": value for name, value in result.items()}

    def _finish_flat_warmup(self):
        if (
            not self.command.flat_warmup_active
            or self.policy_learner.actor_updates < self.train_cfg["flat_warmup_updates"]
        ):
            return
        if len(self.replay_buffer):
            self.replay_buffer.data["done"][(self.replay_buffer.pointer - 1) % self.replay_buffer.capacity].fill_(True)
        self.command.finish_flat_warmup()
        self.observation, _ = self.env.reset()
        self.logger.episode_rewards.running.zero_()
        if self.env.unwrapped.episode_length_buf.any() or self.command.terrain.outside.any():
            raise AssertionError("Terrain transition did not reset native episode state")

    def update_learning_rates(self):
        pairs = dict(
            actor=(self.policy_learner.actor_optimizer, self.options.actor_optimizer),
            critic=(self.policy_learner.value_optimizer, self.options.critic_optimizer),
            world_model=(self.world_model_learner.optimizer, self.options.wm_optimizer),
        )
        return {
            name: set_learning_rate(optimizer, cfg.lr, self.options.schedule, self.learner_round)
            for name, (optimizer, cfg) in pairs.items()
        }

    def _sample_wm_batches(self):
        self.world_model_learner.update_normalization(self.replay_buffer, self.ids)
        return torch.stack(
            [
                TensorDict(
                    self.world_model_learner.sample(self.replay_buffer, self.ids, self.generators["replay"]),
                    batch_size=[],
                )
                for _ in range(self.options.world_model.num_batches)
            ]
        )

    def _update_policy(self, train_actor):
        data = self.wm_env.sample_initial_states()
        inputs = self.wm_env.prepare(data, self.generators["observation"])
        return self.policy_learner.update(inputs, train_actor=train_actor)

    def _combine_metrics(self, metrics, wm, policy):
        metrics.update(self.logger.metrics(self.replay_buffer, self.last_steps, policy.pop("reward_means")))
        metrics.update({key if "/" in key else "Train/" + key: value for key, value in policy.items()})
        metrics.update({key if "/" in key else "WorldModel/" + key: value for key, value in wm.items()})
        metrics.update(
            {
                "Performance/cuda_graph_" + key: float(value)
                for key, value in (self.world_model_learner.capture_status | self.policy_learner.capture_status).items()
            }
        )
        metrics.update(
            {
                "EMA/updates": self.policy_learner.actor_updates,
                "Curriculum/flat_warmup": float(self.command.flat_warmup_active),
                "Curriculum/actor_updates_before_collection": float(self._actor_updates_before_collection),
            }
        )
        return metrics

    def _prepare_training(self):
        if self.log_root is None:
            raise ValueError("Training requires an explicit output directory")
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.logger.open()
        if not (self.log_root / "initial.pt").exists():
            self.save(self.log_root / "initial.pt")
        if len(self.replay_buffer) < self.options.collection.initial_steps:
            self._before_iteration(False)
            self.collect(self.options.collection.initial_steps)

    def _phases(self):
        phases = [] if self.warmup_complete else [("warmup", self.options.collection.warmup_iterations)]
        return phases + [("train", self._requested_iterations)]

    def _diagnostics(self, index, metrics):
        if index % self.options.world_model.validation_interval == 0:
            self.latest_metrics = self.world_model_learner.validate(
                self.replay_buffer, self.ids, self.generators["replay"]
            )
            self.logger.diagnostics(self.latest_metrics, self.current_learning_iteration)
            for key, value in self.latest_metrics.items():
                if key.startswith("current/") and (
                    key.startswith(f"current/h{self.options.world_model.horizon}/") or key.endswith("/root_m")
                ):
                    metrics["WorldModel/" + key] = value

    def _log_iteration(self, metrics, phase, index):
        metrics["Performance/peak_memory_bytes"] = torch.cuda.max_memory_allocated(self.device)
        self.logger.record(
            metrics, phase, self.current_learning_iteration, self.learner_round, self.policy_learner.actor_updates
        )

    def _after_phase(self, phase):
        if phase == "warmup":
            self.warmup_complete = True
            self.save(self.log_root / "warmup.pt")

    def _save_training(self, path):
        self.save(path)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len:
            raise ValueError("SM collection requires native reset/history semantics")
        self._requested_iterations = num_learning_iterations
        self.run()

    def _cleanup(self):
        self.env.unwrapped.remove_transition_observer(self._capture_transition)
        self.logger.close()

    def save(self, path):
        pgmt_checkpoint.save(self, path)

    def load(self, path):
        pgmt_checkpoint.load(self, path)

    def get_inference_policy(self, device=None):
        self.policy.eval()
        return self.policy

    def add_git_repo_to_log(self, path):
        # Source snapshots are saved by the external experiment launcher.
        pass
