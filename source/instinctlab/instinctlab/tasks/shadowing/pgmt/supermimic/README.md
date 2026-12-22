# SuperMimic runtime with PGMT task extensions

This directory copies the desktop SuperMimic runtime and keeps its original module layout.
PGMT subclasses are colocated with their bases and use a `pgmt_` prefix. There is one
`learners/` directory. The previous Collector/Components/core framework is removed.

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

## Multi-GPU heightscan training

```bash
torchrun --standalone --nproc-per-node=2 scripts/instinct_rl/train.py \
  --task Instinct-PGMT-SuperMimic-G1-Newton-v0 --num_envs 2048 --run_name height187-ddp
```

To reuse compiler artifacts between runs, place the wrapper before the training command.
Pass a new cache directory for each run. The first launch creates the four compiler caches.
A later launch can copy a completed cache from the same hardware and software stack.
The training command selects the checkpoint and training settings independently.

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

Multi-GPU runs use eager optimizer updates and retain the configured network compilation mode.
Rank zero writes its training metrics and the shared checkpoint, which also stores the environment
and RNG state for each rank. Resume with the same number of GPUs and the same per-rank configuration.
This path covers the heightscan runner. Depth and SSR require separate synchronization for their
encoder and online predictor, respectively.

For heightscan training, `agent.supermimic.execution.wm_bf16=true` enables BF16 autocast
in the world model while the policy keeps its configured precision. With the default
`bf16_heads=false`, its prediction heads stay in FP32. A full FP32 checkpoint can opt
into this mode on resume. Keep the option enabled on subsequent resumes. The saved actor precision
settings remain compatible with the original heightscan evaluator.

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

Height187 SuperMimic uses L3b by default. Suffix clipping uses terrain family and level,
with motion phase updates disabled. The previous batch's 75th percentile sets a floor,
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

## Height187 uncertainty ablation (V003)

Start each variant from the same G1 Newton task and seed, with L3b enabled.
For full LAFAN use `env.scene.motion_reference.motion_buffers.LAFAN.motion_names=null`.
Set `agent.supermimic.dynamics.ensemble_size=5` for the three ensemble variants.
Leave both policy coefficients at zero for the ensemble control. For the V003 penalty
experiment add `agent.supermimic.policy.uncertainty_penalty=0.01`. For gradient
weighting alone add `agent.supermimic.policy.uncertainty_decay=0.025`.

These deterministic heads share the trunk. Each minibatch resamples full sequences
with replacement independently per head. Each head receives integrated state and
contact supervision. The ensemble rolls forward the mean predicted increment and
averages foot contact probabilities. It does not learn a noise variance.

The raw disagreement u is the sum of the mean population variance across
normalized increment channels and the mean population variance across contact
probabilities. Relative risk is 2u / (u + max(stop_gradient(mean(u)), 1e-8)),
using one reference mean over the batch and horizon. This is a relative score,
not an absolute probability. The penalty subtracts coefficient times risk from
imagined returns per step, including the GAE reward. Reward components logged
under ImaginedReward retain their original units and exclude this penalty.
The decay variant multiplies gradients of each discounted reward contribution
and the terminal bootstrap by exp(-decay * cumulative detached risk), preserving
the forward return and GAE. L3b still clips action gradients.

At H8/H16/H32, uncertainty_error_pearson compares mean disagreement along each
valid held-out rollout with its normalized endpoint state RMSE. Undefined
correlations are omitted. Compare at matched actor updates and terrain stages.
The current replay comes from each run's own policy, so use a shared evaluation
set before attributing a difference in prediction error solely to the model.
