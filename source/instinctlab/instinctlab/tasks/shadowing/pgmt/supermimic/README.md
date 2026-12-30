# SuperMimic runtime with PGMT task extensions

This directory copies the desktop SuperMimic runtime and keeps its original module layout.
PGMT subclasses are colocated with their bases and use a `pgmt_` prefix. There is one
`learners/` directory. The previous Collector/Components/core framework is removed.

For G1 raycast policies, start with [Depth Base v2.0](TEMPORAL_DEPTH.md)
using T1-EMA (single frame) or T6-Online (GRU).
The [v1.0 guide](SINGLE_FRAME_DEPTH.md) covers earlier single-frame checkpoints.

## Source provenance

Copy source: `/home/thl/Desktop/实验/supermimic/src/supermimic`, frozen on 2026-11-12 at
`/home/thl/wt_wbc/work/InstinctLab-reference/supermimic-desktop-source-20261112`.
The desktop Git base is `5efbf114e11f725c31d83e217be987c13c0e4ce2`, but the copied working
tree includes local learner/replay edits and its local FK utility. The frozen source includes
Git status and a patch of tracked local changes. The commit alone does not identify this copy.
Apache-2.0 license and attribution are in `LICENSE-SuperMimic` and `NOTICE`.

The runtime tree, task definitions and original CLI modules are copied. Local untracked
experiment scripts (`diagnostics.py`, optimizer comparison/evaluation scripts and
`tasks/public_tracking.py`) are excluded. Desktop package metadata is not installed over
InstinctLab: PGMT uses the existing IsaacLab/Newton environment. The original mjlab CLI
modules retain their optional dependencies and are not PGMT entry points.

## Base changes versus PGMT extensions

| Copied base | Generic changes in this copy | PGMT extension |
|---|---|---|
| `runners/supermimic_runner.py` | Component factories; post-step terminal fields; shared collect/iteration; phase/log/save hooks extracted from run; optional W&B imports deferred | `runners/pgmt_runner.py` |
| `envs/world_model_env.py` | Reset/step lifecycle hooks for native history and deferred reward extras | `envs/pgmt_world_model_env.py` |
| `learners/wm_learner.py` | Loss/batch/optimizer/capture/summary hooks | `learners/pgmt_wm_learner.py` |
| `learners/policy_learner.py` | Optimizer/capture/summary hooks; reusable critic regression template | `learners/pgmt_policy_learner.py` |
| `learners/learner_utils.py` | Optimizer-group acceptance and capture state support | `learners/pgmt_learner_utils.py` |
| `replay_buffer.py` | FieldSpec supports shaped fields in addition to scalar widths | `pgmt_replay_buffer.py` |
| `models.py`, `representations.py` | Original bases retained; package-local imports/formatting | `pgmt_models.py`, `pgmt_representation.py` |
| `sim_context.py` | Package-local imports/formatting | `pgmt_sim_context.py` |
| `utils/logger.py` | Overridable write sink; lazy optional W&B import | `utils/pgmt_logger.py` |

Across copied files, imports are package-prefixed and formatting follows this repository.
`utils/math.py` explicitly bridges the original WXYZ math API to IsaacLab's XYZW API.
Original tasks no longer auto-register on import. Original artifact downloading delegates
to the provider without a custom digest/cache system. These are real source adaptations,
not a claim of an unmodified vendor snapshot.

PGMT model constructors preserve the current network and initialization instead of allocating
unused upstream models. `PGMTDynamics` and `PGMTGenCoordRepresentation` implement the upstream
representation contract and retain the PGMT contact head, state integration and terrain conditioning.

## Entry and responsibility

Use `scripts/instinct_rl/train.py` with `Instinct-PGMT-SuperMimic-G1-Newton-v0`.
The task recipe is `../config/g1/pgmt_supermimic_cfg.py`; typed algorithm options live in
`config.py`, state slices in `layouts.py`. The default is the existing CNN187 AllCombined recipe.

`BaseRunner → SuperMimicRunner → PGMTSuperMimicRunner` owns assembly and training scheduling.
`WorldModelEnv → MotionTrackingEnv → PGMTWorldModelEnv` owns predicted state, references,
terrain/history and rewards, using inherited reset/step(actions). PolicyLearner owns actor
imagination, objective and critic returns/fitting; WorldModelLearner owns supervised loss.
Batched reward evaluation is explicitly deferred until the end of the imagined trajectory.

See the repository-root `REVIEW.md`, `SM_ARCHITECTURE.md` and `SM_VALIDATION.md` for review order,
contracts and measured validation. Only the Newton PGMT path is validated by this migration;
original mjlab scripts and convergence equivalence require their own checks.

## Height187 training defaults

`Instinct-PGMT-SuperMimic-G1-Newton-v0` uses GPU6 resets, prioritized imagined starts
and two independent randomizations. The sampling preset does not change DR.

- The actor holds each scan for five control steps (10 Hz), refreshing on reset.
  Each episode shifts local X, Y and Z independently by up to ±5 cm. Each new scan
  adds uniform ±3 cm noise per cell. The critic, dynamics and rewards keep the clean
  terrain. MuJoCo uses the checkpoint's scan period without noise.
- Each joint's Kp and Kd scale independently by 0.85–1.15 at startup. The world model
  and critic receive the 58 ratios. Action scales and actor input width stay fixed.

Disable either component independently. To resume a pre-PriorStarts Jin checkpoint,
use these overrides together:

```text
agent.sampling_recipe=jin agent.supermimic.policy.window_clip_grouping=family agent.actor_scan_dr.enabled=false env.events.randomize_actuator_gains=null
```

For older GPU2 or GPU6 runs without DR, use the corresponding sampling preset with
both DR overrides. Changing the gain setting changes the privileged input width.

## Height187 sampling presets

For the standard SuperMimic Height187 training task, choose one preset through
`agent.sampling_recipe`. This changes sampling only. Dataset, seed and training length
remain independent. Use the same preset and overrides on resume. For older checkpoints,
also match the DR settings above and set `agent.supermimic.policy.window_clip_grouping=family`.

| Preset | Platform exterior probability | Real reset selection | Prioritized imagined starts |
| --- | ---: | --- | --- |
| `gpu6` (default) | 0.30 | Direction and level, return bins with lead | yes |
| `gpu2` | 0 | Jin | yes |
| `jin` | 0 | Family and level, motion failure history | no |

Explicit CLI overrides take precedence. For example, to share uphill and downhill
statistics while keeping all spawns on the platform, pass
`agent.terrain_return_sampling=family env.commands.motion.off_platform_spawn_probability=0.0`.
Direction groups by assigned terrain name, regardless of current robot heading.
The curriculum still assigns levels. Return sampling uses one-second bins per
motion and reserves the last 11 frames. Half of resets explore uniformly, 40%
focus on low returns and 10% retain historically difficult bins. Only the latter
two use the 1–3 second lead, shortened near clip starts. Tune
`agent.return_sampler.{gamma,horizon,memory,steepness,explore,keep}`,
`agent.return_bin_seconds` and `agent.reset_lead_range_s` (use `[0.0,0.0]` to disable).

After 100 actor updates, prioritized starts select one batch without replacement
from four batches of candidates, using critic ranks and per-group gradient history.
Override `agent.prioritized_starts`, `agent.priority_start_update`,
`agent.priority_candidate_multiplier` or `agent.priority_num_bins` independently.
Check `Sampling/priority_active` and `Terrain/spawn_off_platform_fraction` in TensorBoard.
Ranks pool gradient and return statistics. Resume restores those tables and starts a fresh
return window because the simulator resets.

## Height187 world-model sampling and validation

Height187 uses every environment for WM normalization, training and imagined policy starts.
Every 500 policy updates, each rank freezes its model and normalization statistics. It scores
the next 32 simulator steps on up to 1024 environments sampled by terrain and level with a
private generator. The ranks sum counts and errors before reporting `WorldModel/delayed/`.
Per-level results go to `wm-metrics.jsonl`. A terrain-stage change, replay overwrite or
resume discards an incomplete window. The 200M freeze budget counts valid training samples,
so using all environments can reach it sooner.

To reproduce the earlier Height187 split and fixed/current diagnostics, set:

```bash
agent.supermimic.world_model.wm_holdout=true \
agent.supermimic.world_model.delayed_validation=false \
agent.supermimic.world_model.validation_interval=100 \
agent.supermimic.world_model.validation_batch=256
```

Keep the original settings on resume. To compare just the training split, change only
`wm_holdout` and leave delayed validation on. Walk-run SSR keeps its own `agent.ssr.holdout_stride`.

## Multi-GPU heightscan training

```bash
torchrun --standalone --nproc-per-node=2 scripts/instinct_rl/train.py \
  --task Instinct-PGMT-SuperMimic-G1-Newton-v0 --num_envs 2048 --run_name height187-ddp
```

On Linux, the Height187 training command above uses up to six Inductor compiler
workers per rank. It divides the visible CPU affinity count by `LOCAL_WORLD_SIZE`
before applying this limit. An explicit `TORCHINDUCTOR_COMPILE_THREADS` takes
precedence. Remove any launcher setting of `1` to enable parallel compilation.

To reuse compiler artifacts between runs, place the wrapper before the training command.
Pass a new cache directory for each run. The first launch creates the four compiler caches.
A later launch can copy a completed cache from the same hardware and software stack.
The training command selects the checkpoint and training settings independently.

For repeated runs on the same trusted machine, a launcher that already sets stable,
writable `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` paths can skip this wrapper.
Use a cache dedicated to your project and software stack. Size, precision and graph
changes can require new compilations. Time to the first policy update includes
simulator initialization, replay collection and warmup. Compare steady iteration
times after CUDA graph capture.

```bash
python scripts/instinct_rl/with_compile_cache.py /runs/first/cache \
  torchrun --standalone --nproc-per-node=4 scripts/instinct_rl/train.py \
  --task Instinct-PGMT-SuperMimic-G1-Newton-v0 --num_envs 2048
python scripts/instinct_rl/with_compile_cache.py --from-cache /runs/first/cache /runs/next/cache \
  torchrun --standalone --nproc-per-node=4 scripts/instinct_rl/train.py \
  --task Instinct-PGMT-SuperMimic-G1-Newton-v0 --num_envs 2048 \
  agent.resume=true "agent.load_run=$TRAIN_LOG_DIR" agent.load_checkpoint=model_2400.pt
```

Environment counts and learner batch sizes are per GPU. DDP averages the actor, critic and
world-model gradients across ranks before optimizer steps. The warmup policy normalizer pools
observations across ranks. Configured learning rates apply directly.

The Height187 recipe captures distributed updates in CUDA graphs when launched with
`TORCH_NCCL_ASYNC_ERROR_HANDLING=0`. Otherwise DDP runs eager updates and retains
the configured network compilation mode. Rank zero writes training metrics and the
shared checkpoint, which stores the environment and RNG state for each rank. Resume
with the same number of GPUs and per-rank configuration. Depth and SSR require separate
synchronization for their encoder and online predictor, respectively.

### Height187 and D0 execution options

New Height187 and D0 runs use **P2-A** on both clusters. Choose a profile
with `agent.execution_profile` or the [Depth launcher](TEMPORAL_DEPTH.md#execution-profiles).
Each DDP rank collects its own environments and trains the world model, policy and critic.

| Profile | Execution | Accepted aliases |
| --- | --- | --- |
| `p2a` (default) | P0, P1 and P2-A | `p2_cluster1_48g`, `p2_cluster4_24g` |
| `p1` | P0 and P1 | `cluster1_48g`, `cluster4_24g` |
| `base` | Original settings | |

Set `RUN_ROOT` to a writable experiment directory. A Height187 example follows.

```bash
TORCH_NCCL_ASYNC_ERROR_HANDLING=0 PYTORCH_ALLOC_CONF=expandable_segments:True \
  torchrun --standalone --nproc-per-node=4 scripts/instinct_rl/train.py \
  --task Instinct-PGMT-SuperMimic-G1-Newton-v0 --num_envs 4096 --max_iterations 20000 \
  --seed 42 --viz none --run_name "height187-p2a" --logroot "${RUN_ROOT:?}" \
  env.scene.motion_reference.motion_buffers.LAFAN.motion_names=null \
  agent.sampling_recipe=gpu6 agent.save_interval=1000
```

All three profiles keep the collection schedule, actor horizon, batch sizes, reward,
sampling and optimizer budgets. P2-A also batches motion reads, caches spawn
bounds and overlaps start selection with an already captured world-model update.
Depth joins that update before the camera grouping collective. It never reuses
Height187 scan features for actor input.
Fresh Height187 P2-A runs use the Depth launcher's compact 1 cm foot raster.
It stores WM ground heights in 0.25 mm units. The actor scan and Newton terrain
keep their original representation. Use `agent.compact_foot_field=false` for
the FP32 raster. Keep the original raster when resuming.

On 48 GB cards use `p2a` or `p2_cluster1_48g`. On 24 GB cards add
`agent.execution_profile=p2_cluster4_24g` to also enable replay deduplication
for standard Height187 observations. Both retain 500 steps per environment
and concurrent survival replay. See the [temporal Depth defaults](TEMPORAL_DEPTH.md#execution-profiles)
for T1-EMA, T4-ONLINE and T6-ONLINE.

Start on idle cards. If memory is still tight, add
`agent.supermimic.execution.actor_recompute=true` first, then
`agent.supermimic.execution.wm_recompute=true` if needed. Larger motion banks,
extra replay diagnostics and other workloads can change peak device memory.

The optimized profiles reuse overlapping references, encoded held scans and frozen model
weights within one update. At the Newton control boundary, a full period with
no reads or resets allows a dense motion refresh. Terrain validation waits
until termination and reward kernels have been queued, then checks the same
rays before observers or replay can consume the transition. Reset validation
remains synchronous. G1-specific CUDA kernels compute body and ankle
kinematics and their first derivatives. The frozen world model recomputes
normalization and SiLU in its backward pass. The critic reads detached features
directly from the actor rollout. On Ada, the two square 2048-wide Muon updates
compute one triangle of each symmetric product and mirror the result. Set
`agent.supermimic.execution.wm_symmetric_muon=false` to use the PyTorch products.
Explicit execution flags override profile defaults.

The optimized profiles use BF16 for hidden layers and the distributed world-model gradient
reduction. The optimizer, action and value outputs, simulated state and rewards
stay in FP32. Rounding can change training trajectories. Policy evaluation still
uses the saved FP32 weights.

On resume, omit the profile to restore the run's execution settings from
`params/agent.yaml`. Runs predating profiles start from `base`. Without the YAML,
the loader uses the checkpoint's stored precision, activation recomputation
and foot raster on top of `base`. Keep the YAML to recover rollout optimizations
that the checkpoint omits. Distributed graph capture depends on the current
launch environment. Explicit overrides take precedence. Keep the original
task, training arguments and rank count. Incompatible checkpoints still fail
the existing validation.

For the original Height187 comparison on a 24 GB card use
`agent.execution_profile=base agent.supermimic.execution.wm_recompute=true`.
The original settings with just Actor recomputation can run out of memory.

For `Instinct-PGMT-SuperMimic-G1-Newton-v0`, the following switches control execution
independently of the batch size, horizon and number of optimizer steps.

- `agent.store_replay_diagnostics=false` omits historical reference windows and
  collection noise kept for debugging. Training reconstructs the reference from
  motion IDs, frame indices and placement. Enable it to inspect the raw samples.
- `agent.deduplicate_replay=true` shares the previous action with the identical
  last-action slice of current proprioception. Only the recent reward rows needed
  for logging are retained. Use `false` with modified last-action observations.
- `agent.tune_newton_mesh=true` schedules more independent mesh queries on compatible
  Newton backends before graph capture. Contact capacity and solver settings stay fixed.
- `agent.tune_newton_contacts=true` increases parallelism for mesh contact
  reduction. Set it to `false` to restore the original reduction order.
- `agent.fused_foot_search=true` uses a tiled CUDA search for the closest sole
  vertex and preserves the selected point's coordinate gradients. Smoothed
  gradients and `false` use the dense search.
- `agent.supermimic.execution.wm_recompute=false` keeps world-model activations
  for the policy backward pass. Set it to `true` to save memory, including
  when resuming. The base profile also enables actor recomputation.
- `agent.supermimic.execution.wm_bf16=true` uses BF16 for fitting and imagination.
  Prediction heads stay in FP32. The actor and critic have independent precision
  flags. Older FP32 checkpoints can resume with WM BF16 enabled.

For a single-node four-GPU job, you can compare the default NCCL settings
with `NCCL_MIN_NCHANNELS=8` set for that launch on all ranks. Leave the DDP
bucket sizes unchanged for this comparison. Measure steady iteration time
and peak device memory on the same GPUs. The result depends on the local
interconnect, so the runner leaves channel selection to NCCL by default.

## G1 head-depth training

The depth extension inherits the same collection and training loop. Its task recipes are:

- `Instinct-PGMT-SuperMimicHeadDepth-G1-Newton-v0`: D1S2, G1 head-mounted camera.
- `Instinct-PGMT-SuperMimicHeadDepthLafanBox-G1-Newton-v0`: full LAFAN and Boxes20, same camera.
- `Instinct-PGMT-SuperMimicHeightLafanBox-G1-Newton-v0`: paired full-LAFAN/Boxes20 heightscan recipe.

`pgmt_head_camera_cfg.py` defines the depth observation, supervision scanner and SM recipe, and
constructs the camera directly at the official G1 head-relative mount on the local torso/head asset. Optical pose and sensor parameters
are saved in the checkpoint contract. The reconstruction target remains on the pelvis/yaw grid.

`PGMTDepthRunner` specializes assembly, replay fields and perception diagnostics. The actor takes
one 48x64 depth frame through a 64-dimensional latent; its existing hidden layers and the critic
remain unchanged. The encoder is trained by masked metric-height reconstruction and world-model
latent prediction. Actor loss detaches the latent at the action-network boundary. Physical inputs
use frozen/online empirical normalization as appropriate; image preprocessing belongs to the sensor.
There is no visual EMA target; policy EMA is a separate checkpoint/deployment choice.

Copied visual primitives and their upstream attribution are documented in
[`perception/PROVENANCE.md`](perception/PROVENANCE.md). Masking, gradient ownership and terminal
image handling are checked by `source/instinctlab/test/pgmt/test_depth_perception.py`; the sibling
`validate_depth.py` checks the Newton training integration and checkpoint reload in an external
validation directory.

### Saved-config depth evaluation

The evaluator uses the registered **training** entry and restores `params/env.yaml`.
It never selects a play-specific environment class. No dataset, terrain mixture, difficulty,
phase or episode-limit override is implicit: omitted settings inherit the saved training value.
Runtime curriculum/sampler history is not reconstructed from the checkpoint.

```text
config/g1/pgmt_terrain_recipe_cfg.py   shared terrain/spawn/curriculum/query-grid recipe
  ├── pgmt_scan187_cfg.py             heightscan policy task
  └── pgmt_head_camera_cfg.py         head-depth task and paired LAFAN/Boxes20 recipe

supermimic/evaluation/
  config.py     training-config restoration and typed, explicit overrides
  policy.py     frozen depth actor/normalizer loading using training model classes
  runner.py     native environment stepping and first-episode lifecycle
  observer.py   collector interface, composition and optional state/RNG purity audit
  metrics.py    raw aligned/world tracking errors, native termination/return accumulation
  contact.py    optional read-only ground-contact measurements
  report.py     per-episode, per-terrain and aggregate output
  cli.py        argument parsing and simulation launch
  presets/      explicit common-cohort evaluation settings
```

Depth and heightscan inherit the shared terrain recipe independently. The shared query grid
also serves the world model and reconstruction supervision; preserving that grid and the legacy
observation layout does not require inheriting the heightscan task. The optical camera is created once at the G1 head mount; its reconstruction labels remain
on the original pelvis/yaw grid. The legacy pelvis-depth task and configuration are removed.

The actor class and constructor arguments come from the checkpoint contract; inference calls
training `PGMTDepthPolicy.collect()`. Collectors attach to the existing
`PGMTTerrainEnv.add_transition_observer()` before reset. They do not change rewards, terminations,
lower-body tolerance, action handling, observations/noise, camera configuration or physics.
The optional contact sensor supplements the original sensor and samples the native control
boundary without changing backend decimation. Only each environment's first episode is scored,
including its terminal step. Primary body errors use the training XY/yaw-aligned target without
subtracting tolerance. World-frame body/root errors are separate; failure flags are native.

Configuration order is task defaults → saved training YAML → settings YAML → explicit CLI flags.
`None` means inherit. Outputs include `training_env.yaml`, `effective_env.yaml`, `config_diff.json`
and `overrides.json`; `env.yaml` retains the effective-config filename used by existing tooling.
The loader currently supports depth policies, not arbitrary PPO/TF checkpoints.

Inherit the training environment (set paths to a checkpoint and an external validation output):

```bash
python scripts/pgmt/evaluate.py \
  --task Instinct-PGMT-SuperMimicHeadDepth-G1-Newton-v0 \
  --checkpoint "$CHECKPOINT" --output "$VALIDATION_OUTPUT" --weights ema --contacts
```

Reproduce the previous A/B cohort explicitly (D1S2, six equal shared terrains, L9, 4000 environments,
9999 seconds, post-flat-warmup phase; geometry stays training-native):

```bash
python scripts/pgmt/evaluate.py \
  --task Instinct-PGMT-SuperMimicHeadDepth-G1-Newton-v0 \
  --checkpoint "$CHECKPOINT" --output "$VALIDATION_OUTPUT" --weights ema --contacts \
  --settings source/instinctlab/instinctlab/tasks/shadowing/pgmt/supermimic/evaluation/presets/d1s2_l9.yaml
```

`python -m instinctlab.tasks.shadowing.pgmt.supermimic.evaluation` remains supported.
`--smoke --num-envs 32 --steps 20` enables within-step state/RNG purity checks. Independent
GPU physics runs are not assumed bitwise deterministic. Retain the same settings preset when
comparing results across evaluator versions; the new default no longer selects that cohort.

## Height187 policy defaults

Standard Height187 suffix clipping groups by the actual terrain name and level
at the replay start, independently of reset sampling. Uphill and downhill slopes and
stairs have separate statistics. The critic keeps the original terrain families.
For L5–L9 stairs, a direction with fewer than 96 windows across ranks uses the
same level's pooled P85. Below 96 pooled windows there is no dynamic increase.
Motion phase updates stay disabled. The previous batch's 75th percentile sets a floor,
so a sudden jump can still clip more than 25% of a batch. The factor 0.5 scales only the
actor gradient through the terminal value. The forward value and critic targets stay unchanged.

To reproduce the original Base or resume a pre-L3b Base checkpoint, append these overrides:

```bash
'agent.supermimic.policy.window_clip="none"' \
'agent.supermimic.policy.window_clip_threshold="family"' \
agent.supermimic.policy.window_clip_phase_rate=0.02 \
agent.supermimic.policy.window_clip_max_fraction=0.0 \
agent.supermimic.policy.terminal_value_gradient=1.0
```
