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

This existing MuJoCo player supports one physical robot. The reference ghost, height scan,
and four terrain attention regions are enabled. The camera remains free; scene changes
preserve the camera instead of following the robot.

In the panel, select a motion, terrain and L0--L9; click the terrain map for XY, set heading
and source time, then choose placement-and-pause or placement-and-play. The scene preview
and MuJoCo collision geometry use the same layout. Flat, upward/downward stairs, random
boxes and the fixed 10/20/30/40 cm box scene are supported. `--start-xy`, `--heading-deg`,
`--motion`, `--start-frame`, `--terrain` and `--level` also set the initial scene.
Space pauses; R resets; G toggles the reference; H toggles the scan; V switches source vs
terrain-adjusted reference display. Time-based reset defaults off (`--reset-seconds 0`);
failure, motion-end and tile-exit resets stay active.

The dashboard records the MuJoCo scene at 960 × 540 and 25 fps. Start and stop
recording next to the playback controls, then download the saved MP4 from the
same panel. It uses the current camera and follows the ghost and scan toggles.
Recording counts simulation time and skips pauses. Files are saved in the
sibling `InstinctLab-local/recordings/<run>/` directory unless
`--recordings-dir` is supplied. Recording uses FFmpeg with libx264 or GStreamer
with x264enc and mp4mux.

The player loads the canonical native `TerrainActor` weights, keeps checkpoint observation
statistics frozen, and bypasses normalization for the 441 terrain values. Joint mapping,
PD, action scales, armature, limits and reset duration come from the saved environment.
NPZ remains WXYZ at the boundary. Scan point order matches the native ray pattern exactly;
the panel converts it to physical XY for display. There is no training, automatic evaluation
or background counterfactual evaluation. Input comparison modes run only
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

## 从文件选地形

普通 PGMT MuJoCo 回放与 `mm_play` 都接受 `--terrain-file terrain.obj` 或
`--terrain-dir DIRECTORY`。两种参数可以一起用，也可以重复指定。显式提供的第一个
`--terrain-file` 作为启动地形。只传目录时，仍以 `--terrain` 指定的内置地形启动，
目录中的 OBJ 会出现在网页的地形下拉框里。目录扫描只读取这一层。

在网页选好地形后，点地图设置复位位置，并选择“应用并播放”或“放置并暂停”。
也可以用 `--start-xy X Y` 和 `--heading-deg` 设置启动位置与朝向。
选中的文件地形只支持手动复位。跌倒、动作结束、走出场地和定时器均不会自动结束或重置。
普通回放到动作末尾时保持末帧参考。换回内置地形后恢复该地形的自动重置。

OBJ 使用米和 Z 轴向上，保留文件的世界坐标。加载器按网格采样顶面，使用 MuJoCo 高度场
处理碰撞。缺测区域和文件范围之外使用低于最低采样点的底面。网页预览和策略扫描使用同一地形，
用于查看由地面高度表示的楼梯、坡面和实测地表。

如果使用现有 T3_27 局部适配，可在普通回放入口用 `--playback-dir` 指向其
`msic-flat` 目录，并提供本次 checkpoint 配套的动作路径和接触标签。

```bash
"$PGMT_MUJOCO_PYTHON" "$PROJECT_DIR/scripts/pgmt/play_mujoco.py" \
  --playback-dir "$ADAPTER" --checkpoint "$CHECKPOINT" \
  --motion "$MOTION" --contacts "$ADAPTER/contacts" --start-frame 5 \
  --terrain-dir "$TERRAIN_DIR"
```
