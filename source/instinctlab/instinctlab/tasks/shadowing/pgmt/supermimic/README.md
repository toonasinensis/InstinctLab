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

## T3_27 heightscan

The Newton task is `Instinct-PGMT-SuperMimic-T3_27-Newton-v0`. It uses the 27-joint
T3 URDF, a 17 × 11 height grid, the existing flat warmup and the terrain curriculum
with flat, ramps, stairs and rough terrain. The URDF and its meshes ship in
`$PROJECT_DIR/source/instinctlab/instinctlab/assets/resources/t3_27/`.
From the center platform to the rim, `stairs_up` rises and `stairs_down` descends.
Saved configurations and checkpoints with the original stair names are translated
on load. TensorBoard logs from those runs retain the labels used when recorded.

TensorBoard's `Terrain/mean_level` and `Terrain/<terrain>_level` curves report means
across the matching environments. `Terrain/<terrain>_max_level` reports their highest
current level at each training update, including separate curves for the two ramp
and stair directions. A terrain with no matching environment has no sample for
that update. Level 9 on this curve means at least one environment is on level 9.

The default T3_27 release script uses the OfflineMM TurnFootTracking PDGains
configuration from
`20261209015206_T3_27_4096_group1_4090_zoffset3m_pushxy1_wmcut_pd08to12_xycorr_init10000_xpgmt`.
The deployed policy is the EMA export at iteration 28000.

```bash
bash "$PROJECT_DIR/train_release_scripts/release_model_T3_27.sh"
```

The script runs on one GPU with 4096 environments, 30000 iterations and seed 42.
It initializes from `model_10000.pt` of the preceding flat-motion run and uses
the `mm_landing_turn35_stock_20261205` offline MM dataset. The default inputs
live in the sibling `InstinctLab-local` directory. Use `PGMT_T3_27_INIT_CHECKPOINT`
or `PGMT_MM_PACKETS` to point to the same inputs on another host.
`INSTINCTLAB_PYTHON`, `MAX_ITERATIONS`, `SEED` and `LOGROOT` are optional.

The release uses XY velocity correction with gain 1.0 and startup
randomization of PD stiffness and damping over 0.8–1.2 times their nominal
values. Collection action noise is zero. Horizontal pushes can change speed
by up to 1.0 m/s, and the world model samples sequences without pushes.
The actor elevation map uses a vertical offset of up to 3.0 m and the
training script's per-episode flat and turning noise settings.

The default release actor acts at 50 Hz and samples its heightscan at 10 Hz.
It refreshes the scan on reset and every five control steps. Each flat episode,
including flat warmup, independently has a 50% probability of using a zeroed
actor heightscan for the whole episode. Proprioception and reference inputs
update each step. The critic and world model receive the current scan at every
step. Imagination uses the held scan, episode phase, and zeroing choice from
replay. Deployment inputs follow the cadence recorded in the checkpoint contract.

`$PROJECT_DIR/train_release_scripts/release_model_T3_27_actor10hz.sh` runs
the previous from-scratch setup with a 10 Hz actor scan and a zeroing
probability of 0.

Set `agent.actor_height_scan_noise_std_m` for independent Gaussian height
noise on each actor scan and `agent.actor_height_scan_random_phase=true` for
per-environment refresh phases. A reset samples a new phase and refreshes the
initial scan. With a 10 Hz scan on the 50 Hz control loop, the next refresh is
uniformly distributed over steps 1 through 5. Later refreshes are five steps
apart. The actor holds the noisy scan between refreshes. The replay carries
the refresh phase and the noise applied to the held scan so imagination starts
with the same input. Critic and world model consume the current unperturbed
scan at each step.

`agent.actor_height_scan_flat_zero_probability` sets the zeroing probability
when launching the task directly.

Set `agent.actor_height_scan_delay_range_ms=[80,120]` to sample a uniform
delivery delay per actor scan. At 50 Hz the possible delays are 4, 5, or 6
control steps. Scan capture stays on its configured schedule. Actor input
holds the latest delivered frame and starts at zero on episode reset until
the first frame arrives. Imagination starts with the same held frame and
pending deliveries from replay. Critic and world model use the current scan.

The optional `agent.actor_elevation_map` settings perturb the actor's local
map. The vertical bias is sampled once per episode. Each captured frame
resamples yaw on the terrain raster, adds a linear height tilt across each
map axis, and adds independent uniform height noise to each cell. At a
scheduled refresh, `repeat_probability` can retain the previous map with
all its perturbations. The first frame is always captured on reset. Replay
stores its seed, pose, and the episode bias so imagination can reconstruct
the same map from the terrain raster.

Set `agent.actor_elevation_map.standing_noise_m=6.5` to add uniform height
noise in `[-6.5, 6.5]` m during static standing clips. Each foot protects
a circle of scan points around its projected ankle position, with radius
`agent.actor_elevation_map.standing_foot_radius_m` (default 0.26 m). These
points retain the ordinary actor map perturbations. The remaining points
are clipped to `[-5, 5]` m after the extra noise. Replay stores the foot
positions at capture time together with the map pose and seed. Imagined
rollouts use the predicted feet for subsequent captures. Critic and world
model receive the regular terrain observations.

Set `agent.actor_elevation_map.side_noise_m=6.5` to apply the same noise
to both lateral bands for all motion clips. The middle band is defined
by `abs(y) <= agent.actor_elevation_map.center_half_width_m` in scan
coordinates. With the default 0.20 m half width and 0.10 m grid step,
the middle five columns retain their usual observations. Flat map
zeroing still applies to the middle band, with the side noise visible
on those frames as well.

Set `agent.actor_elevation_map.flat_noise_m=6.5` to apply that uniform
noise to every actor scan point on flat terrain, across all motion clips.
Flat scan zeroing leaves these noisy frames visible. The terrain family
is captured with the map pose so replay uses the same noise mask.

The T3_27 `Instinct-PGMT-SuperMimic-T3_27-Newton-FlatTransition-v0` task
keeps the release atlas and its difficulty levels. Each active uneven tile
has a 2.4 m square central platform, a terrain band ending at the edge of a
7.8 m square, and flat ground extending to the tile boundary. The rough band
blends to the platforms over 0.3 m. Use
`agent.resume_with_flat_transition_terrain=true` to explicitly carry a
checkpoint from the original atlas into this task. Model, optimizer and
curriculum state continue. Episodes and replay start on the new geometry.

The `Instinct-PGMT-SuperMimic-T3_27-Newton-FlatTransitionBoxes-v0` variant
adds one `boxes` column in place of one rough column in the transition atlas
and uses the 25 cm stair limit from run 37987. It follows the legged_gym
discrete obstacle layout. Twenty rectangular writes sample each dimension
from 1.0, 1.4, and 1.8 m and sample starts on a 0.4 m grid. Later rectangles
overwrite earlier ones where they overlap. The nominal height amplitude at
row `L` is `0.05 + 0.20 * (L / 10)` m, from 5 cm at L0 to 23 cm at L9.
The original integer truncation on the 5 mm height grid gives an L6
amplitude of 16.5 cm. Rectangles sample both signs of the full and half
amplitude. The 2.4 m central platform is cleared after sampling, and the
outer floor starts at the edge of the 12.4 m active square, leaving a
4.0 m flat border on each side of the 20.4 m tile. The `-Play-v0` variant
uses the same terrain. When resuming a checkpoint from the release atlas
with `agent.resume_with_flat_transition_terrain=true`, environments in the
column reassigned to boxes start at L0. Other columns retain their levels.

The `Instinct-PGMT-SuperMimic-T3_27-Newton-FlatTransitionStairLane-v0`
variant adds two stair lane columns to the boxes atlas. The 2.4 m spawn
platform sits at the negative X edge of each tile. The stair lane covers
the remaining 18.0 m to the positive X edge. Its five sections each have
four 30 cm ascent treads, a top landing, four descent treads and a
ground-level landing. Riser heights span 2–25 cm across L0–L9. Each section
samples a width of 1.0–1.4 m, and both landing lengths vary by
level and terrain seed within the available lane length. Across the two
landing types, each continuous flat stretch averages 0.90 m including
the adjacent step at the same elevation.

At each level both columns use the same stair and landing layout. The
`stairs_lane_clean` column has level ground at 0 m on both sides across
the full tile. The `stairs_lane` column retains a 0.78 m clear strip.
Randomized blocks, raised
ridges and recesses extend from the stair shoulders to 3.4 m on each side
of the centerline. Their height perturbations range up to 28 cm on L0 and
95 cm on L9 relative to the local surface. The native 1.0 m wide height
scan covers the clutter on both shoulders even along the centerline.

Lane robots spawn on the centerline facing +X. The new task loads only the
`forward_constant_` and `forward_variable_` groups of the 10-hour H5 used
by the motion-routing experiment. Set `PGMT_T3_27_SHARED_MOTION_H5` to the
locally available copy. Passing a lane edge laterally after entering the
stairs triggers failure in simulation and reduces survival in imagined
rollouts. Reaching the forward tile edge within the lane counts as
completion for the terrain curriculum. Lane episodes have up to 30 seconds,
and reset sampling reserves enough reference frames for that horizon when
the selected clip is long enough. The other terrain columns use the base
task time limit.

Stair lane tasks recover a missed support ray from the validated height raster
when the point and its normal stencil lie inside the raster. If support is
still undefined during a physics step, the affected environments end their
episodes. The console records the environment IDs, tiles, root and foot XY.
The learner excludes these transitions from world-model targets and running
statistics, actor rollout starts and terrain curriculum updates. TensorBoard
records `Terrain/raster_recoveries_total` and `Terrain/isolated_transitions`.
Map construction and spawn validation still require valid terrain support.

The `Instinct-PGMT-SuperMimic-T3_27-Newton-StairTopStanding-v0` variant
samples a standing episode on 25% of resets in each stair lane. It selects
one of five crests uniformly and spawns at the midpoint of its full top
surface facing +X. Five double-support poses come from frame zero of the
configured forward clips. Each static reference holds all poses and sets
all velocities to zero over 511 frames at 50 Hz, including the lookahead
window. Static contact labels use the source collision heights and zero
speed. The real environment and imagined rollouts use the same motion bank
and crest boundaries. Standing episodes finish after about 10 seconds or
end early upon failure. Walking episodes control the terrain curriculum.
The `Standing/` TensorBoard series report completed episodes, failures,
10-second holds and mean duration. Set
`env.commands.motion.standing_bottom_fraction=0.5` to split the standing
resets equally between crests and ground-level landings following each
descent. All five ground-level landings are eligible, including the last
one before the tile edge. Both modes use the selected landing boundaries
in simulation and imagined rollouts. Per-location outcomes appear under
`Standing/top/` and `Standing/bottom/`.

When launching `scripts/instinct_rl/train.py` directly with the task ID, the
motion path can also be set with
`env.scene.motion_reference.motion_buffers.SOMA.path`. The optional
`env.scene.motion_reference.motion_buffers.SOMA.motion_names` selects exact HDF5
group names for a smaller run. The optional `cache_dir` in the same motion buffer
sets the cache location. By default the cache is written to the sibling
`InstinctLab-local/motion_cache/` directory.

To route reference clips by assigned terrain, set
`env.scene.motion_reference.motion_buffers.SOMA.flat_motion_paths` to a list
of additional grouped H5 sources and `nonflat_motion_paths` on the same
buffer to the non-flat sources. The existing `path` is part of the flat pool.
Each source uses the same 50 Hz grouped H5 format and has its own cache. A
path listed in both pools uses one cache and one set of clip IDs. The
optional `env.commands.motion.near_flat_motion_max_levels` maps sub-terrain
names to their highest inclusive flat-pool level. For example,
`{"slope_up": 1, "slope_down": 1}` routes ramps at L0 and L1 to the flat pool.
In command-line overrides, quote the dictionary keys and each H5 path in the lists.
All flat terrain and flat warmup use the flat pool. Each reset samples from the
eligible pool after the curriculum assigns the next tile and level. Replay uses
the sampled clip's ID from the same motion buffer.

The first load validates the named joint columns and computes velocities and
world-frame body targets for each clip. Position and angle differences use a
centered interval within the clip and one-sided intervals at its ends. The cache
stores the named NPZ motion fields, clip boundaries and
`contact`, `valid`, and `bottom`. On disk, quaternions are WXYZ. Loading builds
the same XYZW `MotionSequence` used by the G1 named-NPZ path. Contact labels and
reset clearance use the T3 URDF collision meshes. The differentiable foot reward
uses 32 representative vertices per foot and retains the axis extrema of each
mesh. Disk lookup is keyed by source metadata and the preprocessing contract.
The checkpoint data key also identifies byte-identical source files on different
hosts. Allow about 3.3 GiB for the full motion tensors at 14 tracked bodies, plus
the contact tensors and the memory used by simulation and training.

Set `env.commands.motion.foothold_adaptation=true` to enable online T3 stair
reference adaptation. The existing contact labels determine swing and stance
windows. The planner searches near the source landing point and checks the
center and corners of the URDF foot footprint against the shared height field.
Swing lift anticipates a rising landing surface, and lowering starts later in
the swing when the landing surface is below the takeoff surface. Bounded
Jacobian corrections feed the existing ankle position and joint reference
targets. The real environment and imagined rollout build those targets from
the same motion frames, terrain field and episode placement. The source H5,
reward weights, and course progression rules are kept as configured.

To compare both settings from one trained run, set
`agent.initialize_checkpoint` to its SuperMimic checkpoint. The initializer
loads the actor, EMA actor, critic, world model and normalizers. The optimizers,
replay and curriculum start from the new run's settings. Evaluate on paired
motion phases across fixed levels and report ascent and descent separately.

Set `agent.progress_reward.enabled=true` to gate positive rewards on stairs
while the reference is moving. The default 0.32 s window uses the net XY
displacement of the reference root to define the walking direction. The gate
is active at reference speeds of at least 0.20 m/s. It scales positive rewards
from zero at 0.05 m/s of projected robot progress to one at half the reference
speed. Penalties keep their original values. A signed progress term, weighted
at 0.5 and capped at the reference speed, preserves a gradient at zero progress.
The native reward and imagined return use the same function. Replay carries
the causal position history at each rollout start, with history padded using
the current spawn pose after a reset. The base task configuration leaves the
gate disabled. The default T3_27 training script enables it explicitly.

### Export a T3_27 deployment bundle

Use the project Python environment with `onnx` and `onnxruntime` installed.
The exporter runs on CPU and uses the checkpoint's `params/env.yaml` and
`params/agent.yaml`. Use `--params-dir` if those files are stored separately.
The default destination is `$PROJECT_DIR/tmp/export/<run>/<checkpoint>_<weights>/`,
where `<run>` is the checkpoint's parent directory name. Use `--output-dir` to
choose another destination. The destination directory must be new.

```bash
python "$PROJECT_DIR/scripts/pgmt/export_policy.py" \
  --checkpoint "$RUN_DIR/model_30000.pt"
```

- `policy.onnx` takes one `float32` observation of shape `[1, 1761]` and
  returns one raw action of shape `[1, 27]`. The graph normalizes the
  proprioception and reference terms and passes the raw heightscan through.
  The exporter uses EMA weights by default. Use `--weights raw` for the
  live training actor. The export checks the graph and compares its CPU
  ONNX Runtime output with PyTorch before writing the final directory.
- `metadata.json` records the exact observation slices, frames, units,
  terrain scan geometry and refresh period, policy period, ordered joint names, nominal PD
  gains, action scale and offset, and joint bounds. The gain, effort and
  velocity values come from the saved simulation config. Position bounds
  come from the repository URDF, whose hash is also recorded. Hardware
  motor IDs, encoder calibration and hardware limits belong to the robot
  runtime.

For checkpoints trained with full domain randomization, the bundle uses the
nominal joint offsets and ordered observation sources. The training simulator
applies the randomized offsets, actuator delay and observation perturbations
outside the policy graph.

The runtime supplies proprioception, the reference motion window, root pose
for reference velocity correction, and the local height grid. Build the input
in metadata order and apply the recorded term clipping and scale. Use
`terrain_scan.update_interval_control_steps` to hold the same height grid
across policy steps, and refresh the grid on reset. The graph applies the
learned normalization. Convert its output with
`q_target = action_offset_rad + action_scale * action`, then apply any recorded
target clipping. The offset is the saved default posture for the default T3_27
training recipe, and `delta_action` indicates whether the target also depends on
the current joint position.
