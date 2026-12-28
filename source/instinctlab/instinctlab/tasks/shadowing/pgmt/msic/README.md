# PGMT MuJoCo playback

Run from this checkout:

```bash
bash source/instinctlab/instinctlab/tasks/shadowing/pgmt/msic/play.sh
```

The default checkpoint is the downloaded native terrain `model_9600.pt`. Override it with
`--checkpoint /path/model_N.pt` (the run must also contain `params/env.yaml`), or set
`PGMT_CHECKPOINT`. Set `PGMT_MUJOCO_PYTHON` to select a prepared Python environment.
Local playback dependencies live outside the checkout in the sibling `InstinctLab-reference/`
directory. Set `PGMT_REFERENCE_DIR` to override that location.
The web control panel is http://127.0.0.1:6020 ; change it with `--port`.

## Temporal Depth Base v2

Use the SuperMimic evaluation Python environment with MuJoCo installed. Set
`PGMT_MUJOCO_PYTHON` and `PGMT_REFERENCE_DIR` when using an independent worktree.
For example, set `CK` to the archived checkpoints directory and `DATA` to the
LAFAN directory containing `named/` and `contacts/`. Run from this checkout.

```bash
bash source/instinctlab/instinctlab/tasks/shadowing/pgmt/msic/play.sh \
  --checkpoint "$CK/t6-online-s42/model_50000.pt" \
  --compare "$CK/t1-ema-s42/model_50000.pt" "$CK/t4-online-s42/model_50000.pt" \
  --env-yaml "$CK/t6-online-s42/params/env.yaml" --weights ema \
  --motion "$DATA/named/walk1_subject1.named.npz" --contacts "$DATA/contacts" \
  --terrain stairs --level 6 --start-frame 4405 --start-xy -3.5 -0.3
```

`--weights` selects the actor. Each temporal checkpoint supplies its own encoder
source through `contract.depth.source`. The dashboard shows the architecture
and encoder source. A fresh frame and synchronized proprioception update the
encoder at 10 Hz. The actor uses the held feature at 50 Hz. Reset, placement,
model and input-mode changes start with empty visual history. During pixel
interventions, real and modified streams have separate histories.

MSIC applies the 2.5 m limit to optical depth after ray intersection. Geometry
culling by distance to the origin can otherwise hide a nearby part of the floor.

## D0 and Height187 comparisons

Use the SuperMimic evaluation environment with MuJoCo and Pillow installed.
For standalone EMA exports, provide the saved environment explicitly. For example,

```bash
MUJOCO_GL=egl python scripts/pgmt/play_mujoco.py --headless --web-view \
  --checkpoint b10_40000.pt --compare h_40000.pt a50_40000.pt c10_40000.pt \
  --env-yaml params/env.yaml --weights ema --motion data/named/walk1_subject1.named.npz \
  --contacts data/contacts --terrain stairs --level 6 --start-frame 4405 --start-xy -3.5 -0.3
```

Compare only models with the same G1 environment and height grid. For matching filenames, use
distinct parent directory names. Switching models resets the selected scene and restores real inputs.
`--web-view` shows a live camera on the dashboard. `--replay FILE.mp4` adds a separate prerecorded clip.
`--weights auto` selects EMA for D0 and EMA-only exports, and raw for full height checkpoints.

D0 v2 uses the saved torso mount, FOV and 48 × 32 cropped pixel centres, with MuJoCo rays
against terrain and visual robot meshes. The frozen target encoder receives millimetre
optical depth, refreshed every 1 or 5 control steps and on reset. The height grid remains
available for diagnostics only. The depth controls can replace pixels with 2.5 m, zero
the normalized visual features, or shuffle the pixels. Mesh and contact differences from
the training simulator can change the trajectory.

## Viewer controls

The MuJoCo player shows one physical robot with a reference ghost and a height scan.
The attention actor also shows its four terrain regions. Scene changes preserve the free camera.

In the panel, select a motion, terrain and L0--L9; click the terrain map for XY, set heading
and source time, then choose placement-and-pause or placement-and-play. The scene preview
and MuJoCo collision geometry use the same layout. Flat, upward/downward stairs, random
boxes and the fixed 10/20/30/40 cm box scene are supported. `--start-xy`, `--heading-deg`,
`--motion`, `--start-frame`, `--terrain` and `--level` also set the initial scene.
Space pauses; R resets; G toggles the reference; H toggles the scan; V switches source vs
terrain-adjusted reference display. Time-based reset defaults off (`--reset-seconds 0`);
failure, motion-end and tile-exit resets stay active.

The interactive MuJoCo viewer honors the saved `spawn_height_mode`. Older Height187
CNNs without this setting default to `collision` here. Use `--spawn-height-mode legacy`
for the original viewer placement, or `--spawn-height-mode collision` for the new rule.
The latter samples the training collision surfaces at the reference joint angles and
raises only the robot by the positive depth plus 3 cm. Both modes check remaining
MuJoCo penetration. The scene state reports this extra correction in `collision_lift_m`
and total height above the reference in `total_lift_m`. For historical comparisons,
select the same mode explicitly in the viewer and evaluation.

The player loads native `TerrainActor` (21 × 21) and SuperMimic `TerrainCNNActor` and multi-encoder `CnnActor` checkpoints,
including Height187 (17 × 11). Height models use the selected actor weights, frozen observation statistics,
and the checkpoint's scan size, spacing, and offset for the CNN. Height actors receive raw terrain
heights. Joint mapping, PD, action scales, armature, limits and reset duration come from the saved environment.
NPZ remains WXYZ at the boundary. Scan point order matches the native ray pattern exactly;
the panel converts it to physical XY for display. There is no training, automatic evaluation,
rollout recording or background counterfactual evaluation. Input comparison modes run only
when explicitly selected in the panel.

The G1 MJCF/common helpers are copied from `wbc_parkour/whole_body_tracking/scripts/deploy`;
the existing PGMT placement panel and terrain/runtime are copied from the corresponding
`Desktop/hajimi/whole_body_tracking` player. They are package-owned here, with no runtime
imports from either source repository. Meshes reuse `instinctlab/assets/resources/unitree_g1`, with only the distinct head mesh under `pgmt_g1`.
MuJoCo's explicit clipped torque PD and local primitive terrain differ from Newton training.
This is visual sim-to-sim playback, not a quantitative training evaluation.

`python scripts/pgmt/validate_mujoco.py` checks actor-output parity, native scan ordering,
all 40 catalog entries and placements/headings on all supported terrain layouts. Evidence:
`agents/pgmt_mujoco_validation_20261028/`.
