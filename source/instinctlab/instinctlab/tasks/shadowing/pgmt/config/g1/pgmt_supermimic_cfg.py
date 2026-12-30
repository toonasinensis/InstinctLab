"""Readable training recipes for the composed SuperMimic backend."""

import math
import os
from dataclasses import asdict, replace
from pathlib import Path

from isaaclab.utils import configclass

from instinctlab.tasks.shadowing.pgmt.supermimic.config import (
    DISTRIBUTED_CUDA_GRAPH_FLAGS,
    AnalyticFootRewardCfg,
    ContactRewardCfg,
    ExecutionCfg,
    RepresentationCfg,
    SuperMimicCfg,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import D0Config
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_live import TemporalConfig
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.reset_sampling import ReturnSamplerCfg
from instinctlab.utils.instinct_rl_cli import load_saved_yaml

from .agents.instinct_rl_ppo_cfg import AlgorithmCfg, NormalizersCfg
from .pgmt_scan187_cfg import G1PGMTScan187EnvCfg


@configclass
class HeightScanActorCfg:
    class_name: str = "instinctlab.tasks.shadowing.pgmt.models.terrain_cnn:TerrainCNNActor"
    scan_shape: tuple = (17, 11)


@configclass
class FourGlimpseActorCfg:
    class_name: str = "instinctlab.tasks.shadowing.pgmt.models.terrain:TerrainActor"


def full_recipe(*, l3b=True):
    """Height187 uses R6c on top of L3b. Other backends opt out of the entire clipping recipe."""
    cfg = SuperMimicCfg()
    policy = cfg.policy
    if l3b:
        policy = replace(
            policy,
            window_clip="suffix",
            window_clip_threshold="context",
            window_clip_phase_rate=0.0,
            window_clip_max_fraction=0.25,
            window_clip_dynamic=True,
            window_clip_split_survival=True,
            terminal_value_gradient=0.5,
        )
    lr = 2e-4 * math.sqrt(2)
    return replace(
        cfg,
        policy=policy,
        actor_optimizer=replace(cfg.actor_optimizer, lr=lr),
        wm_optimizer=replace(cfg.wm_optimizer, lr=lr),
        critic_optimizer=replace(cfg.critic_optimizer, lr=lr),
    )


def height187_recipe(*, window_clip_grouping="family"):
    cfg = full_recipe()
    # NCCL graph capture requires this launch setting before process group creation.
    capture = int(os.getenv("WORLD_SIZE", "1")) > 1 and os.getenv("TORCH_NCCL_ASYNC_ERROR_HANDLING") == "0"
    return replace(
        cfg,
        policy=replace(cfg.policy, window_clip_grouping=window_clip_grouping),
        dynamics=replace(cfg.dynamics, foot_patch=True),
        world_model=replace(
            cfg.world_model, wm_holdout=False, delayed_validation=True, validation_interval=500, validation_batch=1024
        ),
        collection=replace(cfg.collection, replay_steps=500, freeze_after=200_000_000),
        execution=replace(
            cfg.execution,
            compile="chain",
            wm_bf16=True,
            wm_recompute=False,
            distributed_actor_cuda_graph=capture,
            distributed_critic_cuda_graph=capture,
            distributed_wm_cuda_graph=capture,
        ),
    )


def baseline_recipe():
    cfg = full_recipe(l3b=False)
    return replace(
        cfg,
        representation=RepresentationCfg(kind="delta", loss_scale="running"),
        execution=ExecutionCfg(compile="none", cuda_graph=False),
        actor_optimizer=replace(cfg.actor_optimizer, kind="adam"),
        wm_optimizer=replace(cfg.wm_optimizer, weight_decay=1e-5),
        critic_optimizer=replace(cfg.critic_optimizer, kind="adam"),
    )


@configclass
class G1PGMTSuperMimicCfg:
    sampling_recipe: str = "jin"
    prioritized_starts: bool | None = None
    priority_start_update: int = 100
    priority_candidate_multiplier: int = 4
    priority_num_bins: int = 32
    runner_class_name: str = "instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_runner:PGMTSuperMimicRunner"
    seed: int = 42
    device: str = "cuda:0"
    policy: HeightScanActorCfg = HeightScanActorCfg(
        class_name="instinctlab.tasks.shadowing.pgmt.models.restored_cnn:CnnActor"
    )
    normalizers: NormalizersCfg = NormalizersCfg()
    supermimic: dict = asdict(height187_recipe())
    foot_contact: dict = asdict(ContactRewardCfg())
    analytic_foot: dict = asdict(AnalyticFootRewardCfg())
    termination_softness: dict = dict(height_m=0.03, tilt_cos=0.04, body_m=0.04)
    flat_warmup_updates: int = 2000
    terrain_gate_ramp: int = 1
    # Training reconstructs reference windows from motion, frame and placement.
    # Opt in only when inspecting historical raw references and collection noise.
    store_replay_diagnostics: bool = False
    tune_newton_mesh: bool = True
    tune_newton_contacts: bool = True
    fused_foot_search: bool = True
    initialize_checkpoint: str | None = None
    max_iterations: int = 1000000000
    save_interval: int = 1000
    experiment_name: str = "pgmt_supermimic"
    run_name: str = "Full"
    init_at_random_ep_len: bool = False
    resume: bool = False
    load_run: str | None = ".*"
    load_checkpoint: str = "model_.*.pt"


_PROFILE_ALIASES = {
    "cluster1_48g": "p1",
    "cluster4_24g": "p1",
    "p2_cluster1_48g": "p2a",
    "p2_cluster4_24g": "p2a",
}


def _saved_execution(path):
    """Read only execution settings. Older standalone checkpoints omit rollout-only flags."""
    params = Path(path).parent / "params" / "agent.yaml"
    if params.is_file():
        agent = load_saved_yaml(params)
        return agent.get("execution_profile", "base"), agent["supermimic"]["execution"], agent

    import torch

    contract = torch.load(path, map_location="meta", weights_only=True)["supermimic"]["contract"]
    execution = contract["options"]["execution"].copy()
    for flag in ("wm_bf16", "actor_bf16", "critic_bf16", "wm_reduce_bf16"):
        # Early WM-only files kept wm_bf16 in options. Later contracts omit disabled flags.
        execution[flag] = contract.get(flag, execution.get(flag, False))
    return "base", execution, {"compact_foot_field": "foot_field_units" in contract}


@configclass
class Height187SamplingCfg(G1PGMTSuperMimicCfg):
    """Sampling and actor scan settings for standard Height187 training."""

    compact_foot_field: bool = False
    single_stream_survival: bool = False
    deduplicate_replay: bool = False
    sampling_recipe: str = "gpu6"
    execution_profile: str = "p2a"
    supermimic: dict = asdict(height187_recipe(window_clip_grouping="direction"))
    actor_scan_dr: dict = dict(enabled=True, period_steps=5, offset_m=0.05, noise_m=0.03)
    terrain_return_sampling: str | None = None
    return_sampler: dict = asdict(ReturnSamplerCfg())
    return_bin_seconds: float = 1.0
    reset_lead_range_s: tuple = (1.0, 3.0)

    def configure_sampling(self, env_cfg, overrides, *, resume_path=None):
        explicit = {token.lstrip("+").partition("=")[0] for token in overrides}
        execution = self.supermimic["execution"]
        if resume_path is not None:
            profile, saved, agent = _saved_execution(resume_path)
            for key in ("compact_foot_field", "single_stream_survival", "deduplicate_replay"):
                if key in agent and f"agent.{key}" not in explicit:
                    setattr(self, key, agent[key])
            if "agent.execution_profile" not in explicit:
                self.execution_profile = profile
                for name, value in saved.items():
                    key = f"agent.supermimic.execution.{name}"
                    if name in execution and name not in DISTRIBUTED_CUDA_GRAPH_FLAGS and key not in explicit:
                        execution[name] = value
                        explicit.add(key)

        compact_replay = self.execution_profile == "p2_cluster4_24g"
        self.execution_profile = _PROFILE_ALIASES.get(self.execution_profile, self.execution_profile)
        if self.execution_profile not in ("base", "p1", "p2a"):
            raise ValueError(f"Unknown Height187 execution_profile {self.execution_profile}")
        if self.execution_profile != "base":

            def default(name, value):
                if f"agent.supermimic.execution.{name}" not in explicit:
                    execution[name] = value

            foot_patch = self.supermimic["dynamics"]["foot_patch"]
            # A10/A50 predict a visual latent in a separate joint transition.
            # Its trunk and foot input do not use the physical-only rollout path.
            depth = getattr(self, "depth", {})
            depth_variant = depth.get("variant", "")
            joint_wm = depth_variant.startswith("A")
            for name, value in dict(
                compact_references=True,
                compact_clip=True,
                stream_updates=True,
                overlap_collection=True,
                share_foot_fk=foot_patch and not joint_wm,
                fused_ankles=foot_patch,
                fused_actor=True,
                cache_actor_scan=self.actor_scan_dr["enabled"] and self.supermimic["policy"]["window_clip"] != "exact",
                fused_body_fk=True,
                shared_critic_buffer=True,
                wm_symmetric_muon=True,
                wm_bf16=True,
                actor_bf16=True,
                critic_bf16=True,
                wm_recompute=False,
                # Both devices fit the retained actor with the shared critic
                # buffer. Recomputing saves memory at the expense of speed.
                actor_recompute=False,
            ).items():
                default(name, value)
            mixed_wm = execution["wm_bf16"] or execution["bf16"]
            default("wm_reduce_bf16", mixed_wm)
            default("reuse_wm_weights", mixed_wm and not joint_wm)
            default("fused_frozen_wm", execution["reuse_wm_weights"])
            if self.execution_profile == "p2a":
                # Limit temporal defaults to the measured encoder, source and camera history.
                temporal = (depth.get("architecture"), depth.get("source"), depth.get("frames")) in {
                    ("t1", "ema", 32),
                    ("t4", "online", 52),
                    ("t6", "online", 48),
                }
                if resume_path is None and (not depth or temporal):
                    if "agent.compact_foot_field" not in explicit:
                        self.compact_foot_field = foot_patch
                    if (compact_replay or temporal) and "agent.deduplicate_replay" not in explicit:
                        last = env_cfg.observations.policy.last_action
                        self.deduplicate_replay = (
                            not self.store_replay_diagnostics
                            and last.noise is None
                            and last.clip is None
                            and last.scale is None
                        )
                if "env.scene.motion_reference.motion_buffers.LAFAN.load_chunk_frames" not in explicit:
                    env_cfg.scene.motion_reference.motion_buffers["LAFAN"].load_chunk_frames = 65536
                default("skip_terminal_history", True)
                default("cache_spawn", True)
                default("fuse_motion_reads", True)
                default("collect_policy_only", execution["skip_terminal_history"])
                default(
                    "capture_collection_actor", execution["cuda_graph"] or execution["distributed_actor_cuda_graph"]
                )
                # Prepare policy inputs in parallel with WM compute and NCCL.
                # On both 4090 variants, delaying the final bucket join
                # separately did not shorten the full WM step.
                # J10 must prepare the auxiliary encoder gradients before policy learning.
                default("pipeline_starts", execution["stream_updates"] and depth_variant != "J10LN")
        if self.sampling_recipe not in ("jin", "gpu2", "gpu6"):
            raise ValueError(f"Unknown sampling_recipe {self.sampling_recipe}")
        if self.prioritized_starts is None:
            self.prioritized_starts = self.sampling_recipe != "jin"
        if self.terrain_return_sampling is None:
            self.terrain_return_sampling = "direction" if self.sampling_recipe == "gpu6" else "jin"
        key = "env.commands.motion.off_platform_spawn_probability"
        if not any(token.lstrip("+").partition("=")[0] == key for token in overrides):
            env_cfg.commands.motion.off_platform_spawn_probability = 0.3 if self.sampling_recipe == "gpu6" else 0.0


@configclass
class D0Cfg(Height187SamplingCfg):
    runner_class_name: str = "instinctlab.tasks.shadowing.pgmt.supermimic.runners.d0_runner:D0Runner"
    actor_scan_dr: dict = dict(enabled=False)
    policy: HeightScanActorCfg = HeightScanActorCfg(
        class_name="instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0:D0Actor"
    )


@configclass
class D0A50Cfg(D0Cfg):
    depth: dict = asdict(D0Config("A50"))


@configclass
class D0A10Cfg(D0Cfg):
    depth: dict = asdict(D0Config("A10"))


@configclass
class D0A10FullCfg(D0Cfg):
    depth: dict = asdict(D0Config("A10", max_latent_age=None))


@configclass
class D0B50Cfg(D0Cfg):
    depth: dict = asdict(D0Config("B50"))


@configclass
class D0B10Cfg(D0Cfg):
    depth: dict = asdict(D0Config("B10"))


@configclass
class D0C10Cfg(D0Cfg):
    depth: dict = asdict(D0Config("C10"))


@configclass
class D0D10Cfg(D0Cfg):
    policy: HeightScanActorCfg = HeightScanActorCfg(
        class_name="instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0:D10Actor"
    )
    depth: dict = asdict(D0Config("D10"))


@configclass
class G1PGMTSuperMimicBaselineCfg(G1PGMTSuperMimicCfg):
    tune_newton_contacts: bool = False
    policy: HeightScanActorCfg = HeightScanActorCfg()
    supermimic: dict = asdict(baseline_recipe())
    run_name: str = "Baseline"


@configclass
class Height187PPOAlgorithmCfg(AlgorithmCfg):
    learning_rate = 3e-4
    entropy_coef = 0.0  # Exploration has the same fixed standard deviation as Base.
    num_mini_batches = 16


@configclass
class G1PGMTHeight187PPOCfg(G1PGMTSuperMimicCfg):
    tune_newton_contacts: bool = False
    policy: HeightScanActorCfg = HeightScanActorCfg()
    runner_class_name: str = "instinctlab.tasks.shadowing.pgmt.height187_ppo:Height187PPORunner"
    supermimic: dict = asdict(full_recipe(l3b=False))
    algorithm: Height187PPOAlgorithmCfg = Height187PPOAlgorithmCfg()
    num_steps_per_env: int = 24
    max_iterations: int = 30000
    save_interval: int = 100
    experiment_name: str = "pgmt_height187_ppo"
    run_name: str = "Height187PPO"


@configclass
class G1PGMTSuperMimicTFEnvCfg(G1PGMTScan187EnvCfg):
    """The original 21x21 scan with the unchanged four-glimpse TF policy."""

    height_scan: dict = dict(size=(2.0, 2.0), spacing=0.1, offset=(0.0, 0.0))


@configclass
class G1PGMTSuperMimicTFCfg(G1PGMTSuperMimicBaselineCfg):
    policy: FourGlimpseActorCfg = FourGlimpseActorCfg()
    run_name: str = "FourGlimpseTF"


@configclass
class D0B10LNCfg(D0Cfg):
    policy: HeightScanActorCfg = HeightScanActorCfg(
        class_name="instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0:LNActor"
    )
    depth: dict = asdict(D0Config("B10LN"))


@configclass
class D0C10LNCfg(D0Cfg):
    policy: HeightScanActorCfg = HeightScanActorCfg(
        class_name="instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0:LNActor"
    )
    depth: dict = asdict(D0Config("C10LN"))


@configclass
class D0D10LNCfg(D0Cfg):
    policy: HeightScanActorCfg = HeightScanActorCfg(
        class_name="instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0:PolicyLNActor"
    )
    depth: dict = asdict(D0Config("D10LN"))


@configclass
class D0J10LNCfg(D0Cfg):
    policy: HeightScanActorCfg = HeightScanActorCfg(
        class_name="instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0:JointLNActor"
    )
    depth: dict = asdict(D0Config("J10LN"))


@configclass
class D0TemporalCfg(D0C10LNCfg):
    runner_class_name: str = "instinctlab.tasks.shadowing.pgmt.supermimic.runners.temporal_runner:TemporalRunner"
    depth: dict = asdict(TemporalConfig("C10LN"))
