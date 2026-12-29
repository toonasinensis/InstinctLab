"""Typed algorithm configuration. Task geometry/rewards remain in the environment config."""

from dataclasses import asdict, dataclass, field
from typing import Literal


@dataclass(frozen=True)
class OptimizerCfg:
    kind: Literal["adam", "adamw", "muon"] = "adam"
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    clip_grad_value: float = 0.0


DISTRIBUTED_CUDA_GRAPH_FLAGS = (
    "distributed_actor_cuda_graph",
    "distributed_critic_cuda_graph",
    "distributed_wm_cuda_graph",
)

# Execution details only. Do not add these keys to the portable policy / resume contract.
ROLLOUT_EXECUTION_FLAGS = (
    "compact_references",
    "stream_updates",
    "compact_clip",
    "share_foot_fk",
    "cache_actor_scan",
    "fused_actor",
    "fused_body_fk",
    "fused_frozen_wm",
    "reuse_wm_weights",
    "shared_critic_buffer",
    "fused_ankles",
    "wm_symmetric_muon",
    "overlap_collection",
    "skip_terminal_history",
    "cache_spawn",
    "overlap_wm_buckets",
    "pipeline_starts",
    "fuse_motion_reads",
    "collect_policy_only",
    "capture_collection_actor",
)


@dataclass(frozen=True)
class ExecutionCfg:
    compile: Literal["none", "selective", "chain"] = "selective"
    cuda_graph: bool = True
    # Opt in for NCCL DDP. Set TORCH_NCCL_ASYNC_ERROR_HANDLING=0 before initializing the group.
    distributed_actor_cuda_graph: bool = False
    distributed_critic_cuda_graph: bool = False
    distributed_wm_cuda_graph: bool = False
    capture_warmup: int = 3
    actor_recompute: bool = True
    wm_recompute: bool = True
    bf16: bool = False
    bf16_heads: bool = False
    wm_bf16: bool = False  # Enable dynamics autocast independently of policy precision.
    wm_reduce_bf16: bool = False  # Use BF16 for the WM gradient collective, FP32 for the optimizer.
    wm_symmetric_muon: bool = False  # Compute one triangle of the WM Muon Gram products on Ada.
    actor_bf16: bool = False  # Height187 actor only. Keep actions and the simulated state in float32.
    critic_bf16: bool = False  # Value hidden layers only. Preserve the final scalar projection.
    compact_references: bool = False  # Reuse overlapping frames within a single imagined trajectory.
    stream_updates: bool = False  # Order captured updates on the caller stream without waiting on the host.
    overlap_collection: bool = False  # Prefetch due Newton references and check terrain before committing a transition.
    skip_terminal_history: bool = False  # Keep terminal scans and noise draws, omit the unused PPO history.
    cache_spawn: bool = False  # Reuse static platform bounds and the reset pose for terrain probes.
    overlap_wm_buckets: bool = False  # Start NCCL on each WM bucket and join before gradient clipping.
    pipeline_starts: bool = False  # Prepare actor candidates while replaying the current WM update.
    fuse_motion_reads: bool = False  # Gather native reference data and masks with one launch per window.
    collect_policy_only: bool = False  # The SM critic uses imagined states, not the native PPO observation.
    capture_collection_actor: bool = False  # Replay native inference from current weights on an independent graph.
    compact_clip: bool = False  # Compute per-cell quantiles over sorted windows.
    share_foot_fk: bool = False  # Reuse ankle transforms for support and the following WM input.
    cache_actor_scan: bool = False  # Reuse encoded scans within an actor update, preserving their gradients.
    fused_actor: bool = False  # Compile observation normalization, unpacking and the network together.
    fused_body_fk: bool = False  # G1 CUDA forward and analytical VJP for imagined body rewards.
    fused_frozen_wm: bool = False  # Rematerialize pointwise ops only in the frozen WM trunk.
    reuse_wm_weights: bool = False  # Cast frozen weights once per policy update, including survival replay.
    shared_critic_buffer: bool = False  # Pass rollout features directly to the critic graph.
    fused_ankles: bool = False  # Fuse the two six-joint chains and their Jacobian products.


@dataclass(frozen=True)
class RepresentationCfg:
    kind: Literal["delta", "velocity", "structured"] = "velocity"
    loss_scale: Literal["running", "bryson"] = "bryson"
    nominal_error: tuple[float, ...] = (0.01, 0.02, 0.1, 0.3, 0.1, 3.14)
    error_floor: tuple[float, ...] = (0.003, 0.005, 0.02, 0.05, 0.003, 0.05)
    state_norm_epsilon: float = 1e-2
    delta_norm_epsilon: float = 1e-4
    height_clip_m: float = 5.0


@dataclass(frozen=True)
class DynamicsCfg:
    match_delta_initialization: bool = True
    hidden_width: int = 2048
    hidden_layers: int = 3
    terrain_widths: tuple[int, ...] = (128, 64)
    predict_contact: bool = True
    contact_bce_weight: float = 0.1
    probability_epsilon: float = 1e-6
    contact_threshold: float = 0.5
    foot_patch: bool = False  # G1 Height187: add 2 x 7 x 5 fine-terrain clearances only to the WM.


@dataclass(frozen=True)
class PolicyLearnerCfg:
    horizon: int = 32
    batch_size: int = 4096
    gamma: float = 0.99
    lam: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_hidden: tuple[int, ...] = (512, 256, 128)
    value_upper_bound: float | None = None
    value_gradient_weight: float = 0.0
    gradient_epsilon: float = 0.05
    gradient_batch_size: int = 4096
    gradient_scale_floor: float = 1e-3
    denominator_epsilon: float = 1e-12
    ema_decay: float = 0.995
    # Per-window BPTT gradient clipping (off = base behaviour). "suffix": one backward, action-gradient
    # hooks scale step t by min(1, c*m_f / |g_{i,t:H}|); "exact": two-stage VJP, whole-window weights.
    # m_f is an EMA of the per-family median window action-gradient norm.
    window_clip: str = "none"
    window_clip_mult: float = 2.0
    window_clip_decay: float = 0.99
    window_clip_keep_failures: bool = False
    # "family": threshold = c * m_f (above). "context": threshold = c * exp(a[family, level] + b[motion, phase]),
    # a = EMA of the per-(family, level) median of log|g|, b = running median of log|g| - a per (motion, phase bin
    # of window_clip_phase_seconds), moved at most window_clip_phase_rate (log units) per update; only outliers
    # within their own context are clipped.
    window_clip_threshold: str = "family"
    window_clip_grouping: str = "family"  # terrain family or terrain name at the imagined start
    window_clip_phase_seconds: float = 1.0
    window_clip_phase_rate: float = 0.02
    # Smooth weight 1/sqrt(1 + (|g|/threshold)^2) instead of min(1, threshold/|g|).
    window_clip_soft: bool = False
    # Cap on the clipped share (0 = off): the threshold never drops below the (1 - max_fraction) quantile of the
    # previous update's norms in the same family (context mode: same family and level, after the phase residual),
    # so a sudden jump of all gradient norms cannot get most windows clipped while the EMA catches up.
    window_clip_max_fraction: float = 0.0
    # Independently raise hard-stair thresholds and separate uncertain survival gradients.
    window_clip_dynamic: bool = False
    window_clip_split_survival: bool = False
    # Scale on the actor gradient that flows through the bootstrapped terminal value V(s_H) (1 = base behaviour,
    # 0 = V(s_H) still enters the objective value but gives no actor gradient). Critic targets are unchanged.
    terminal_value_gradient: float = 1.0


@dataclass(frozen=True)
class WorldModelLearnerCfg:
    horizon: int = 8
    batch_size: int = 2048
    num_batches: int = 10
    holdout_stride: int = 8
    wm_holdout: bool = True
    delayed_validation: bool = False
    validation_horizons: tuple[int, ...] = (8, 16, 32)
    validation_batch: int = 256
    validation_interval: int = 100

    def training_ids(self, ids):
        return ids[ids % self.holdout_stride != 0] if self.wm_holdout else ids


@dataclass(frozen=True)
class CollectionCfg:
    replay_steps: int = 1000
    freeze_after: int = 0  # Global valid WM rows after flat warmup. Zero keeps inputs adaptive.
    history_length: int = 10
    steps_per_update: float = 2.5
    initial_steps: int = 32
    warmup_iterations: int = 32
    action_noise: float = 0.1
    update_normalizer_during_warmup: bool = True
    sampling_attempts: int = 8
    sampling_oversample: int = 2


@dataclass(frozen=True)
class ScheduleCfg:
    duration: int = 250000
    min_factor: float = 0.03


@dataclass(frozen=True)
class SeedCfg:
    world_model: int = 1741
    replay: int = 2909
    actor: int = 8009
    collection: int = 9001
    critic: int = 10009
    value: int = 11003
    observation: int = 12007
    gradient: int = 15013


@dataclass(frozen=True)
class SuperMimicCfg:
    representation: RepresentationCfg = field(default_factory=RepresentationCfg)
    dynamics: DynamicsCfg = field(default_factory=DynamicsCfg)
    policy: PolicyLearnerCfg = field(default_factory=PolicyLearnerCfg)
    world_model: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
    collection: CollectionCfg = field(default_factory=CollectionCfg)
    execution: ExecutionCfg = field(default_factory=ExecutionCfg)
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    seeds: SeedCfg = field(default_factory=SeedCfg)
    actor_optimizer: OptimizerCfg = field(
        default_factory=lambda: OptimizerCfg(kind="muon", betas=(0.9, 0.95), clip_grad_value=0.1)
    )
    wm_optimizer: OptimizerCfg = field(default_factory=lambda: OptimizerCfg(kind="muon"))
    critic_optimizer: OptimizerCfg = field(default_factory=lambda: OptimizerCfg(kind="muon"))

    def validate(self):
        if self.execution.compile not in ("none", "selective", "chain"):
            raise ValueError("Unknown compilation mode")
        if self.representation.kind not in ("delta", "velocity", "structured"):
            raise ValueError("Unknown state representation")
        if self.representation.loss_scale not in ("running", "bryson"):
            raise ValueError("Unknown WM loss scale")
        if not 0 <= self.policy.ema_decay < 1 or not 0 < self.policy.gamma <= 1:
            raise ValueError("Invalid EMA decay or discount")
        if self.collection.freeze_after < 0:
            raise ValueError("Input normalization sample budget cannot be negative")
        if self.collection.steps_per_update < 1:
            raise ValueError("At least one real step is required per update")
        required = max(self.policy.horizon, self.world_model.horizon, *self.world_model.validation_horizons)
        if not required <= self.collection.initial_steps <= self.collection.replay_steps:
            raise ValueError("Initial collection and replay must cover every horizon")
        if (
            min(
                self.policy.horizon,
                self.policy.batch_size,
                self.policy.critic_epochs,
                self.policy.critic_minibatches,
                self.world_model.horizon,
                self.world_model.batch_size,
                self.world_model.num_batches,
                self.world_model.validation_interval,
                self.schedule.duration,
            )
            < 1
        ):
            raise ValueError("Horizons, batch sizes, update counts and schedule duration must be positive")
        if self.collection.history_length < 2:
            raise ValueError("Causal replay requires at least two history samples")
        if not 0 <= self.policy.lam <= 1 or not 0 <= self.schedule.min_factor <= 1:
            raise ValueError("Lambda and minimum LR factor must be in [0, 1]")
        wm = self.world_model
        if wm.validation_batch < 1 or not wm.validation_horizons or min(wm.validation_horizons) < 1:
            raise ValueError("Validation needs a positive batch and horizons")
        if (
            wm.delayed_validation
            and wm.validation_interval * self.collection.steps_per_update < max(wm.validation_horizons) + 1
        ):
            raise ValueError("Delayed validation must finish before the next snapshot")
        if wm.holdout_stride < 2:
            raise ValueError("WM holdout must leave training environments")
        captures_policy = (
            self.execution.cuda_graph
            or self.execution.distributed_actor_cuda_graph
            or self.execution.distributed_critic_cuda_graph
        )
        if captures_policy and self.policy.value_gradient_weight:
            raise ValueError("Value-gradient updates currently require eager optimizer updates")
        if self.policy.window_clip not in ("none", "suffix", "exact"):
            raise ValueError("policy.window_clip must be one of none, suffix, exact")
        if self.policy.window_clip_split_survival and self.policy.batch_size % 32:
            raise ValueError("Sparse survival replay requires a policy batch divisible by 32")
        if self.policy.window_clip_dynamic or self.policy.window_clip_split_survival:
            if self.policy.window_clip != "suffix" or self.policy.window_clip_threshold != "context":
                raise ValueError("Dynamic and split clipping require suffix clipping with context thresholds")
            if self.policy.window_clip_keep_failures or self.policy.window_clip_soft:
                raise ValueError("Dynamic and split clipping use hard clipping without failure overrides")
        if self.policy.window_clip != "none" and self.policy.value_gradient_weight:
            raise ValueError("Window gradient clipping does not support value-gradient updates")
        if self.policy.window_clip_mult <= 0 or not 0 <= self.policy.window_clip_decay < 1:
            raise ValueError("window_clip_mult must be positive and window_clip_decay in [0, 1)")
        if self.policy.window_clip_grouping not in ("family", "direction"):
            raise ValueError("policy.window_clip_grouping must be family or direction")
        if self.policy.window_clip_threshold not in ("family", "context"):
            raise ValueError("policy.window_clip_threshold must be family or context")
        if not 0 <= self.policy.window_clip_max_fraction < 1:
            raise ValueError("policy.window_clip_max_fraction must be in [0, 1)")
        if not 0 <= self.policy.terminal_value_gradient <= 1:
            raise ValueError("policy.terminal_value_gradient must be in [0, 1]")
        if self.policy.window_clip_phase_seconds <= 0 or self.policy.window_clip_phase_rate < 0:
            raise ValueError("policy.window_clip_phase_seconds must be positive and window_clip_phase_rate >= 0")


def from_dict(values: dict) -> SuperMimicCfg:
    defaults = asdict(SuperMimicCfg())
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown SuperMimic configuration sections: {sorted(unknown)}")
    defaults.update(values)
    result = SuperMimicCfg(
        representation=RepresentationCfg(**defaults["representation"]),
        dynamics=DynamicsCfg(**defaults["dynamics"]),
        policy=PolicyLearnerCfg(**defaults["policy"]),
        world_model=WorldModelLearnerCfg(**defaults["world_model"]),
        collection=CollectionCfg(**defaults["collection"]),
        execution=ExecutionCfg(**defaults["execution"]),
        schedule=ScheduleCfg(**defaults["schedule"]),
        seeds=SeedCfg(**defaults["seeds"]),
        actor_optimizer=OptimizerCfg(**defaults["actor_optimizer"]),
        wm_optimizer=OptimizerCfg(**defaults["wm_optimizer"]),
        critic_optimizer=OptimizerCfg(**defaults["critic_optimizer"]),
    )
    result.validate()
    return result


@dataclass(frozen=True)
class ContactRewardCfg:
    enabled: bool = True
    match: float = 1.5
    support: float = 0.25
    penetration: float = 0.5
    slip: float = 1.0
    height_scale: float = 0.05
    penetration_scale: float = 0.02
    penetration_tolerance: float = 0.005
    warmup_updates: int = 500
    ramp_updates: int = 500


@dataclass(frozen=True)
class AnalyticFootRewardCfg:
    enabled: bool = True
    grid_x: int = 5
    grid_y: int = 3
    drop: float = 0.1
    drop_temperature: float = 0.01
    terrain_margin: float = 0.009
    acceleration_threshold: float = 30.0
    tau: float = 0.06
    illegal_weight: float = -1.0
    acceleration_weight: float = -0.01
