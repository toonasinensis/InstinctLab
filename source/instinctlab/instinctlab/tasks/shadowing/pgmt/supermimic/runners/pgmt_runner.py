"""IsaacLab/Newton task specialization of the copied SuperMimic runner."""

import copy
import math
import os
import torch
import torch.distributed as dist
from collections import deque
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from instinct_rl.modules.normalizer import EmpiricalNormalization
from instinct_rl.utils.utils import get_subobs_size

from isaaclab.utils import string_to_callable

from instinctlab.tasks.shadowing.pgmt.analytic_foot_rewards import AnalyticFootRewards
from instinctlab.tasks.shadowing.pgmt.foot_rewards import FootContactRewards
from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField

from ...models.restored_cnn import CnnActor
from ...selection import CLIP_DIRECTIONS
from ..actor_scan import ActorScan
from ..config import DISTRIBUTED_CUDA_GRAPH_FLAGS, from_dict
from ..distributed import world_size
from ..envs.pgmt_world_model_env import PGMTWorldModelEnv
from ..foot_patch import CompactFootField, FootPatch
from ..layouts import RobotLayout
from ..learners.pgmt_delayed_validation import DelayedValidation
from ..learners.pgmt_learner_utils import compile_function, set_learning_rate
from ..learners.pgmt_policy_learner import PGMTActorCriticPolicyLearner
from ..learners.pgmt_wm_learner import PGMTWorldModelLearner
from ..pgmt_models import (
    PGMTDynamics,
    PGMTPolicy,
    PolicyInputBatch,
    PolicyNormalizer,
    Value,
    initialize_shared_dynamics,
)
from ..pgmt_replay_buffer import PGMTReplayBuffer
from ..pgmt_representation import REPRESENTATIONS
from ..pgmt_sim_context import PGMTSimContext, ordinary
from ..priority_starts import choose_starts, update_bins
from ..utils.pgmt_logger import PGMTLogger
from ..utils.pgmt_mdp import PGMTMDP, CollectionGraph
from ..utils.pgmt_rewards import AnalyticRewards
from ..utils.pgmt_terrain import BilinearTerrain
from . import pgmt_checkpoint
from .reset_sampling import ReturnSamplerCfg
from .supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg, WorldModel
from .terrain_sampling import TerrainReturnSampler


def _tune_mesh_queries(native, *, tune_contacts=False):
    """Use one warp per convex-vs-terrain query before the first Newton graph capture."""
    # Newton's default targets a few complex queries. G1 has ~31 small,
    # independent queries per environment. Only change scheduling on the
    # known mesh-only backend, never the contact buffers or solver settings.
    backend = getattr(native.sim, "backend_manager", None)
    pipeline = getattr(backend, "_collision_pipeline", None)
    phase = getattr(pipeline, "narrow_phase", None)
    if (
        getattr(backend, "_graph", None) is None
        and getattr(phase, "has_meshes", False)
        and not getattr(phase, "has_heightfields", True)
        and getattr(phase, "tile_size_mesh_convex", None) == 256
        and hasattr(phase, "num_tile_blocks")
    ):
        phase.tile_size_mesh_convex = 32
        phase.num_tile_blocks = max(phase.num_tile_blocks, min(65536, 16 * native.num_envs))
        # The reduction kernel shares Newton's grid-stride launch budget.
        # Spread the contact workload across up to one block per scene.
        # Changing reduction order can change individual contact points.
        if (
            tune_contacts
            and getattr(phase, "block_dim", None) == 128
            and getattr(phase, "mesh_triangle_block_dim", None) == 32
            and getattr(phase, "reduce_contacts", False)
            and hasattr(phase, "total_num_threads")
        ):
            phase.total_num_threads = max(phase.total_num_threads, phase.block_dim * min(native.num_envs, 4096))


class PGMTSuperMimicRunner(SuperMimicRunner):
    supports_distributed = True

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.train_cfg = train_cfg
        self.options = from_dict(train_cfg["supermimic"])
        recipe = train_cfg.get("sampling_recipe", "jin")
        if recipe not in ("jin", "gpu2", "gpu6"):
            raise ValueError(f"Unknown sampling_recipe {recipe}")
        priority = train_cfg.get("prioritized_starts")
        self.priority = recipe in ("gpu2", "gpu6") if priority is None else priority
        if self.priority:
            bins = train_cfg["priority_num_bins"]
            if bins < 2 or train_cfg["priority_candidate_multiplier"] < 1 or train_cfg["priority_start_update"] < 0:
                raise ValueError("Invalid prioritized start settings")
            if self.options.policy.window_clip == "none":
                raise ValueError("Prioritized starts require window gradient measurements")
            self.start_ema = torch.zeros(bins, device=device)
        self.world_size = world_size()
        self.rank = dist.get_rank() if self.world_size > 1 else 0
        if any(getattr(self.options.execution, name) for name in DISTRIBUTED_CUDA_GRAPH_FLAGS):
            if self.world_size < 2 or dist.get_backend() != "nccl":
                raise ValueError("Distributed CUDA Graph requires a multi-GPU NCCL process group")
            if os.environ.get("TORCH_NCCL_ASYNC_ERROR_HANDLING") != "0":
                raise ValueError("Set TORCH_NCCL_ASYNC_ERROR_HANDLING=0 before initializing NCCL for graph capture")
        if self.world_size > 1:
            if not self.supports_distributed:
                raise ValueError(f"Distributed training is not supported by {type(self).__name__}")
            if self.options.execution.cuda_graph:
                # The DDP reducers run outside the single-process optimizer captures.
                self.options = replace(self.options, execution=replace(self.options.execution, cuda_graph=False))
        self.log_root = None if log_dir is None else Path(log_dir)
        self.device = torch.device(device)
        self.generators = {
            name: torch.Generator(device=self.device).manual_seed(
                train_cfg["seed"] + self.rank + getattr(self.options.seeds, name)
            )
            for name in ("replay", "actor", "collection", "critic", "observation", "gradient")
        }
        self.current_learning_iteration = self.learner_round = self.collection_steps = 0
        self.terrain_input_samples = 0
        self.step_accumulator = 0.0
        self.warmup_complete = False
        self.normalize_during_warmup = self.options.collection.update_normalizer_during_warmup
        self.latest_metrics, self.terminal = {}, {}
        cfg = SuperMimicRunnerCfg(
            max_iterations=train_cfg["max_iterations"],
            save_interval=train_cfg["save_interval"],
            run_name=train_cfg["run_name"],
            history_length=self.options.collection.history_length,
        )
        super().__init__(env, cfg, task_id="PGMT", device=self.device)
        if self.options.execution.stream_updates and self.device.type == "cuda":
            # The three replays and their input copies execute on the caller's
            # stream, in order. Warmup joins it before returning as well.
            self._stage_events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            for update in (
                self.world_model_learner._captured_update,
                self.policy_learner._actor_update,
                self.policy_learner._critic_update,
            ):
                if hasattr(update, "synchronize_on_replay"):
                    update.synchronize_on_replay = False
        self.replay_buffer.store_diagnostics = train_cfg.get("store_replay_diagnostics", True)
        if train_cfg.get("deduplicate_replay") and not self.replay_buffer.store_diagnostics:
            self.replay_buffer.deduplicate = True
            self.logger.recent_rewards = deque(maxlen=math.ceil(self.options.collection.steps_per_update))
        self.ids = torch.arange(env.num_envs, device=self.device)
        self.delayed = (
            self.validation_type(self.world_model_learner, self.rank)
            if self.options.world_model.delayed_validation
            else None
        )
        self.observation, _ = env.get_observations()
        self._fit_stream = None
        if (
            self.options.execution.pipeline_starts
            and self._stage_events is not None
            and (type(self.wm_env) is PGMTWorldModelEnv or (self.depth_actor and not self.depth.joint_reconstruction))
        ):
            self._fit_stream = torch.cuda.Stream(self.device)
        self.env.unwrapped.add_transition_observer(self._capture_transition)
        if self.options.execution.overlap_collection and self.device.type == "cuda":
            self.env.unwrapped.overlap_collection = hasattr(self.command.reference, "prefetch_control_step")
        self._policy_only = False
        if self.options.execution.skip_terminal_history:
            from .terminal_checks import height187_terminal_checks, stateless_native_critic

            self.env.unwrapped.terminal_checks = height187_terminal_checks(self.env.unwrapped)
            self._policy_only = (
                self.env.unwrapped.terminal_checks is not None
                and self.options.execution.collect_policy_only
                and (type(self.wm_env) is PGMTWorldModelEnv or self.depth_actor)
                and stateless_native_critic(self.env.unwrapped)
            )
        if (
            self.options.execution.cache_spawn
            and self.command.cfg.randomize_platform_spawn
            and self.command.cfg.spawn_root_only
        ):
            from ...mdp.platform_spawn import RootSpawn

            self.command.root_spawn = RootSpawn(self.command.spawn_half_extents, self.command.cfg)
        if self.options.execution.fuse_motion_reads and hasattr(self.command.motion, "frame_gathers"):
            self.command.motion.frame_gathers = {}
        if train_cfg.get("initialize_checkpoint"):
            pgmt_checkpoint.initialize_legacy_weights(self, train_cfg["initialize_checkpoint"])

    policy_type = PGMTPolicy
    depth_actor = False
    validation_type = DelayedValidation
    imagination_type = PGMTWorldModelEnv
    policy_learner_type = PGMTActorCriticPolicyLearner
    _policy_normalizer = staticmethod(PolicyNormalizer)
    _create_dynamics = staticmethod(PGMTDynamics)

    def _collection_fields(self):
        return {}

    def _build_world_model(self):
        env, cfg, options, device = self.env, self.train_cfg, self.options, self.device
        native = env.unwrapped
        if device.type == "cuda" and cfg.get("tune_newton_mesh", False):
            _tune_mesh_queries(native, tune_contacts=cfg.get("tune_newton_contacts", False))
        grouping = cfg.get("terrain_return_sampling") or (
            "direction" if cfg.get("sampling_recipe") == "gpu6" else "jin"
        )
        if grouping not in ("jin", "family", "direction"):
            raise ValueError(f"Unknown terrain_return_sampling {grouping}")
        if grouping != "jin":
            command = native.command_manager.get_term("motion")
            manager = native.reward_manager
            ceiling = native.step_dt * sum(
                max(0.0, manager.get_term_cfg(name, group).weight)
                for group, names in manager.active_terms.items()
                for name in names
            )
            columns = command.terrain.column_families.tolist() if grouping == "family" else command.terrain.column_names
            bin_frames = round(cfg["return_bin_seconds"] * 50)
            lead_frames = [round(t * 50) for t in cfg["reset_lead_range_s"]]
            sampler = TerrainReturnSampler(
                command.label_lengths,
                columns,
                native.scene.terrain.terrain_origins.shape[0],
                env.num_envs,
                ceiling,
                ReturnSamplerCfg(**cfg["return_sampler"]),
                bin_frames=bin_frames,
                lead_frames=lead_frames,
            )
            command.return_sampler = sampler
            command.sampling_contract["terrain_return"] = dict(
                version=1,
                grouping=grouping,
                bin_frames=bin_frames,
                lead_frames=lead_frames,
                lengths=command.label_lengths.tolist(),
                max_step_reward=ceiling,
                **asdict(sampler.cfg),
            )
            print(f"[PGMT] Terrain return sampling {grouping}, {sampler.rows} rows x {sampler.width} bins")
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
                else HeightField.from_context(
                    command.terrain,
                    native.cfg.heightfield_resolution,
                    scan_mode=getattr(native.cfg, "heightfield_scan_mode", "bilinear"),
                    grad_sigma=getattr(native.cfg, "heightfield_grad_sigma", 0.0),
                )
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
        self.clip_columns = None
        if options.policy.window_clip_grouping == "direction":
            rows = [CLIP_DIRECTIONS.index(name) for name in command.terrain.column_names]
            self.clip_columns = torch.tensor(rows or [0], device=device, dtype=torch.uint8)
        object.__setattr__(representation, "terrain", terrain)
        initialize_shared_dynamics(dynamics, cfg["seed"] + options.seeds.world_model, native.cfg.decimation)
        if options.dynamics.foot_patch:
            if scan_width != 187 or type(dynamics) is not PGMTDynamics:
                raise ValueError("Foot patch requires the Height187 state-based world model")
            fine = HeightField.from_context(command.terrain, FootPatch.resolution).to(device)
            if cfg.get("compact_foot_field", False):
                fine = CompactFootField(fine)
            patch = FootPatch(rewards.support_kinematics, fine)
            if options.execution.fused_ankles:
                patch.enable_fused_poses()
            dynamics.enable_foot_patch(patch, cfg["seed"])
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
        )
        self.input_batch = None
        if isinstance(actor, CnnActor):
            self.input_batch = PolicyInputBatch(policy.normalizer, mdp.proprio_size, mdp.history_length, layout.joints)
            # Term-major history ends with the most recent action. Keep all references and the scan.
            mdp.value_start = mdp.proprio_size - layout.joints
        observation_width = mdp.observation_layout.width - mdp.value_start
        width = observation_width + layout.feature_width + context.shape[-1] + mdp.critic_context_width
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(cfg["seed"] + options.seeds.value)
            value = Value(width, options.policy.critic_hidden, bf16=options.execution.critic_bf16).to(device)
        foot_rewards = FootContactRewards(
            rewards, cfg["foot_contact"], fused_search=cfg.get("fused_foot_search", False)
        )
        analytic_foot = AnalyticFootRewards(rewards, cfg["analytic_foot"]) if cfg["analytic_foot"]["enabled"] else None
        if (cfg["foot_contact"]["enabled"] or analytic_foot is not None) and not options.dynamics.predict_contact:
            raise ValueError("Enabled contact rewards require the foot probability head")
        self._capture_actor = options.execution.cuda_graph or options.execution.distributed_actor_cuda_graph
        self._collect_action = policy.collect
        if self._capture_actor and device.type == "cuda":
            mdp.capture_collection_fk(options.execution.capture_warmup)
            # The camera and its recurrent state advance before this fixed-size graph.
            if options.execution.capture_collection_actor and (type(actor) is CnnActor or self.depth_actor):
                self._collect_action = CollectionGraph(policy.collect, options.execution.capture_warmup)
        self.policy, self.mdp, self.value = policy, mdp, value
        self.foot_rewards, self.analytic_foot = foot_rewards, analytic_foot
        self.wm_env = self.imagination_type(
            dynamics, mdp, context, self.replay_buffer, foot_rewards, analytic_foot, options
        )
        self.wm_env.sample_generator = self.generators["actor"]
        scan_cfg = cfg.get("actor_scan_dr", {}).copy()
        if scan_cfg.pop("enabled", False):
            self.generators["scan"] = torch.Generator(device=device).manual_seed(cfg["seed"] + self.rank + 1_000_000)
            self.wm_env.actor_scan = ActorScan(
                mdp, self.generators["scan"], compile_sample=options.execution.compile == "chain", **scan_cfg
            )
        if options.execution.fused_actor or options.execution.cache_actor_scan:
            if not isinstance(actor, CnnActor) or not (type(self.wm_env) is PGMTWorldModelEnv or self.depth_actor):
                raise ValueError("Fused policy execution requires the Height187 or D0 actor and environment")
        if options.execution.cache_actor_scan:
            if self.wm_env.actor_scan is None or options.policy.window_clip == "exact":
                raise ValueError("Encoded scan reuse requires a held actor scan and single-pass clipping")
            policy.encode_scan = compile_function(actor.encode_scan, options.execution.compile != "none")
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
        if cfg.get("single_stream_survival") and hasattr(self.policy_learner, "survival_replay"):
            self.policy_learner.survival_replay.stream = None
        if options.execution.compile != "none":
            if options.execution.fused_actor:
                policy.normalized_action = compile_function(policy.normalized_action, True)
            else:
                policy.network.action_from_inputs = compile_function(policy.network.action_from_inputs, True)
            self._compile_dynamics(dynamics)

    def _compile_dynamics(self, dynamics):
        dynamics.predict_delta = compile_function(dynamics.predict_delta, True)

    def checkpoint_extra_contract(self):
        contract = {}
        if self.priority:
            contract.update(
                priority_start_update=self.train_cfg["priority_start_update"],
                priority_candidate_multiplier=self.train_cfg["priority_candidate_multiplier"],
                priority_num_bins=len(self.start_ema),
            )
        if self.train_cfg.get("compact_foot_field", False):
            contract["foot_field_units"] = CompactFootField.units
        if self.wm_env.actor_scan is not None:
            contract["actor_scan_dr"] = self.train_cfg["actor_scan_dr"]
        gains = self.env.unwrapped.cfg.events.randomize_actuator_gains
        if gains is not None:
            contract["gain_dr"] = {k: v for k, v in gains.params.items() if k != "asset_cfg"}
        return contract

    def _build_logger(self, **kwargs):
        return PGMTLogger(self.env, self.mdp, self.foot_rewards, self.analytic_foot, self.log_root, **kwargs)

    def _motion_times(self):
        return self.command.frame_ids.clone()

    def _capture_transition(self, dt):
        self.terminal, terms = self.mdp.capture_transition(
            self.foot_rewards,
            self.analytic_foot,
            self.ids,
            dt,
            compact=self.options.execution.compact_references and not self.replay_buffer.store_diagnostics,
        )
        if self.replay_buffer.deduplicate:
            self.logger.recent_rewards.append(terms)
        self.logger.episode_rewards.add(terms, self.env.unwrapped.reset_buf.bool())
        sampler = self.command.return_sampler
        if sampler is not None:
            manager = self.env.unwrapped.termination_manager
            truncated = manager.time_outs.bool()
            clip_end = manager.get_term("motion_end").bool()
            sampler.record(
                self.sampling_frames,
                self.terminal["native_reward"].sum(-1),
                manager.terminated.bool() & ~truncated,
                clip_end,
                truncated & ~clip_end,
            )

    def _post_step_fields(self, dones, extras):
        fields = dict(
            self.terminal, done=ordinary(dones.bool()), failure=ordinary(self.env.unwrapped.reset_terminated.bool())
        )
        if not self.replay_buffer.store_diagnostics:
            # This is the float cast of a binary sensor used for real reward computation.
            fields["next_contact"] = fields["next_contact"].bool()
        return fields

    @property
    def inputs_frozen(self):
        budget = self.options.collection.freeze_after
        return budget > 0 and self.terrain_input_samples >= budget

    @torch.inference_mode()
    def step(self):
        native = self.env.unwrapped
        if self.input_batch is None and not self.warmup_complete and self.normalize_during_warmup:
            self.policy.normalizer.update(self.observation)
        diagnostics = self.replay_buffer.store_diagnostics
        contact = self.command.contacts.contact
        record = dict(
            contact=ordinary(contact.float() if diagnostics else contact),
            previous_action=ordinary(native.action_manager.action),
            support=ordinary(self.command.terrain.support_z),
            history=ordinary(self.mdp.raw_history(self.observation)),
            episode_step=ordinary(native.episode_length_buf),
            **{key: ordinary(value) for key, value in self.mdp.placement().items()},
        )
        if self.clip_columns is not None:
            # Snapshot the actual tile before simulation/reset. The critic still consumes the original family.
            column = self.command.terrain.actual_tile[:, 1].clamp(0, len(self.clip_columns) - 1)
            record["clip_direction"] = ordinary(self.clip_columns[column])
        noise = (
            torch.randn(
                self.env.num_envs, self.env.num_actions, device=self.device, generator=self.generators["collection"]
            )
            * self.options.collection.action_noise
        )
        record.update(self._collection_fields())
        if diagnostics:
            record["previous_ref_velocity"] = ordinary(self.command.contacts.previous_ref_velocity)
            record["action_noise"] = ordinary(noise)
        if self.command.return_sampler is not None:
            # Credit the tile assigned at spawn, even on an out-of-bounds transition.
            terrain = native.scene.terrain
            self.sampling_frames = self.command.return_sampler.encode(
                terrain.terrain_types, terrain.terrain_levels, record["motion"], record["frame"]
            )
        state = ordinary(self.rewards.state())
        actor_obs = self.collection_actor_input(state, record)
        action = self._collect_action(actor_obs) + noise
        if self.input_batch is not None and not self.inputs_frozen:
            self.input_batch.observe(self.observation, action)
        native.collecting_policy_only = self._policy_only
        try:
            self.observation, _, _, info = self._step_and_store(action, state, extra_fields=record)
        finally:
            native.collecting_policy_only = False
        self._step_metrics = {key: ordinary(value) for key, value in info["step"].items()}
        # PGMT records episode rewards before reset and obtains lengths from replay.
        # The generic console logger would copy a second, unused set to the host.
        return self.env.num_envs

    def collection_actor_input(self, state, record):
        scan = self.wm_env.actor_scan
        if scan is None:
            return self.observation
        return scan.observation(self.observation, scan.collect(state, record))

    def _finish_collection(self):
        self.policy.finish_collection()
        if self.inputs_frozen:
            return
        if self.input_batch is not None:
            self.input_batch.finish()
        elif self.world_size > 1 and not self.warmup_complete and self.normalize_during_warmup:
            self.policy.normalizer.sync_across_processes()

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
        if self.command.return_sampler is not None:
            self.command.return_sampler.reset_window()
        self.command.finish_flat_warmup()
        self.observation, _ = self.env.reset()
        self.logger.episode_rewards.running.zero_()
        native = self.env.unwrapped
        if native.episode_length_buf.any() or self.command.terrain.outside.any():
            raise AssertionError("Terrain transition did not reset native episode state")
        # Re-arm after reset so the old flat episodes cannot consume the new deadlines.
        terminations = native.termination_manager
        if "initial_time_out" in terminations.active_terms:
            terminations.get_term_cfg("initial_time_out").func.stagger()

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
        # The crossing batch updates both policy and WM inputs. Freeze on the next collection.
        samples = self.world_model_learner.update_normalization(
            self.replay_buffer, self.ids, input_ema=self.input_batch is not None, freeze_inputs=self.inputs_frozen
        )
        if self.options.collection.freeze_after and not self.command.flat_warmup_active:
            self.terrain_input_samples += samples
        return self.world_model_learner.training_batches(self.replay_buffer, self.ids, self.generators["replay"])

    def _reset_update_graphs(self):
        # Reusing a retired handle after its last graph was freed trips the
        # caching allocator's use_count assertion. Keep the DDP stream intact.
        replacement_pool = torch.cuda.graph_pool_handle()
        for update in (
            self.policy_learner._actor_update,
            self.policy_learner._critic_update,
            self.world_model_learner._captured_update,
        ):
            if hasattr(update, "reset"):
                update.reset()
                update.pool_override = replacement_pool

    def _fit_and_prepare_policy(self, train_actor):
        stream = self._fit_stream
        if stream is None or not train_actor or not self.world_model_learner.capture_status["wm"]:
            return super()._fit_and_prepare_policy(train_actor)
        # Only the already captured WM step moves to the side stream. Its
        # shared pool cannot be reused by actor or critic until the join.
        # Retain batches on the caller stream through the input copies.
        batches = self._sample_wm_batches()
        caller = torch.cuda.current_stream(self.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                wm = self.world_model_learner.update(batches)
            # Reads replay, static terrain, current critic and separate RNGs.
            # Never run the rollout with last iteration's dynamics.
            prepared = self._prepare_policy_inputs(train_actor)
        finally:
            caller.wait_stream(stream)
        return wm, partial(self._update_from_inputs, prepared=prepared)

    def _prepare_policy_inputs(self, train_actor):
        if (
            train_actor
            and self.train_cfg.get("compact_foot_field")
            and self.device.type == "cuda"
            and not getattr(self, "_actor_pool_ready", False)
        ):
            # Drop inactive warmup blocks once, before compiling the first full BPTT update.
            torch.cuda.empty_cache()
            self._actor_pool_ready = True
        active = (
            self.priority
            and train_actor
            and self.policy_learner.actor_updates >= self.train_cfg["priority_start_update"]
        )
        data = self.wm_env.sample_initial_states(
            initial_frame_only=not self.options.policy.window_clip_keep_failures,
            multiplier=self.train_cfg["priority_candidate_multiplier"] if active else 1,
        )
        if active:
            data, group, weight, diagnostics = choose_starts(self, data)
        else:
            group = weight = diagnostics = None
        if self.depth_actor and self._fit_stream is not None:
            # Camera grouping has its own collective and may retire the WM graph
            # on overflow. Only the preceding replay and start selection overlap WM.
            torch.cuda.current_stream(self.device).wait_stream(self._fit_stream)
        inputs = self.wm_env.prepare(
            data, self.generators["observation"], defer_contexts=train_actor and self._capture_actor
        )
        if (
            train_actor
            and getattr(self.wm_env, "graph_overflow", False)
            and self.policy_learner.capture_status["actor"]
        ):
            # A second, eager BPTT workspace does not fit alongside the captured
            # rollout on 24 GB devices. Retire all three users of the shared pool
            # before the rare dynamic step. Every rank made the same decision.
            self._reset_update_graphs()
            torch.cuda.empty_cache()
        if self.priority:
            # Keep the captured input schema stable across activation.
            inputs["importance"] = weight if active else torch.ones(len(data["env_id"]), device=self.device)
        return inputs, group, weight, diagnostics

    def _update_policy(self, train_actor):
        return self._update_from_inputs(train_actor, self._prepare_policy_inputs(train_actor))

    def _update_from_inputs(self, train_actor, prepared):
        inputs, group, weight, diagnostics = prepared
        active = group is not None
        metrics = self.policy_learner.update(inputs, train_actor=train_actor)
        if self.priority:
            metrics["Sampling/priority_active"] = float(active)
            norm = metrics.pop("start_gradient", None)
            if active:
                raw = norm / weight
                update_bins(self.start_ema, group, raw, torch.isfinite(raw))
                metrics.update(diagnostics)
                metrics["Sampling/gradient_groups"] = (self.start_ema > 0).float().sum()
        return metrics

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
        if self.options.collection.freeze_after:
            metrics["InputEMA/terrain_samples"] = self.terrain_input_samples
            metrics["InputEMA/frozen"] = float(self.inputs_frozen)
        if hasattr(self.command, "spawn_counts"):
            total, exterior = self.command.spawn_counts.unbind()
            metrics["Terrain/spawn_off_platform_fraction"] = exterior / total.clamp_min(1)
        return metrics

    def _prepare_training(self):
        if self.log_root is None:
            raise ValueError("Training requires an explicit output directory")
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.logger.open()
        initial = self.log_root / "initial.pt"
        needs_initial = [self.rank == 0 and not initial.exists()]
        if self.world_size > 1:
            dist.broadcast_object_list(needs_initial, src=0, device=self.device)
        if needs_initial[0]:
            self.save(initial)
        if len(self.replay_buffer) < self.options.collection.initial_steps:
            self._before_iteration(False)
            self.collect(self.options.collection.initial_steps)

    def _phases(self):
        phases = [] if self.warmup_complete else [("warmup", self.options.collection.warmup_iterations)]
        return phases + [("train", self._remaining_iterations)]

    def _diagnostics(self, index, metrics):
        if self.delayed is not None:
            if not self.warmup_complete:
                return
            step = self.current_learning_iteration + 1
            values = self.delayed.step(
                self.world_model_learner.dynamics,
                self.replay_buffer,
                step,
                self.collection_steps,
                self.command.flat_warmup_active,
            )
            if values:
                self.latest_metrics = {"delayed/" + key: value for key, value in values.items()}
                self.logger.diagnostics(self.latest_metrics, step)
                metrics.update(
                    {"WorldModel/" + key: value for key, value in self.latest_metrics.items() if "/L" not in key}
                )
            return
        if self.options.world_model.wm_holdout and index % self.options.world_model.validation_interval == 0:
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
        remaining = num_learning_iterations - self.current_learning_iteration
        if remaining < 0:
            raise ValueError("The total training iteration budget precedes this run's checkpoint")
        if remaining == 0 and self.warmup_complete:
            return
        self._remaining_iterations = remaining
        self.run()

    def _cleanup(self):
        self.policy_learner.release_distributed_graphs()
        self.world_model_learner.release_distributed_graph()
        self.env.unwrapped.remove_transition_observer(self._capture_transition)
        if self.options.execution.overlap_collection:
            self.env.unwrapped.overlap_collection = False
        if self.options.execution.skip_terminal_history:
            self.env.unwrapped.terminal_checks = None
        if self.options.execution.cache_spawn:
            self.command.root_spawn = None
        if self.options.execution.fuse_motion_reads and hasattr(self.command.motion, "frame_gathers"):
            self.command.motion.frame_gathers = None
        self.logger.close()

    def save(self, path):
        pgmt_checkpoint.save(self, path)

    def load(self, path):
        captured = any(self.policy_learner.capture_status.values()) or any(
            self.world_model_learner.capture_status.values()
        )
        pgmt_checkpoint.load(self, path)
        if captured:
            self._reset_update_graphs()

    def get_inference_policy(self, device=None):
        self.policy.eval()
        return self.policy

    def add_git_repo_to_log(self, path):
        # Source snapshots are saved by the external experiment launcher.
        pass
