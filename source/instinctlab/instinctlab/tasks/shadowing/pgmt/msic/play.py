"""Single-robot PGMT MuJoCo playback and interactive terrain/spawn selection."""

import argparse
import numpy as np
import signal
import time
import torch
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import mujoco

from . import pgmt_visualization
from .dashboard import Dashboard
from .file_motion import FileMotionCatalog
from .file_terrain import TerrainFiles, add_terrain_file_args
from .pgmt_recording import VideoRecorder
from .pgmt_runtime import REFERENCE_DISPLAYS, PGMTMuJoCo, validate_reset_seconds
from .pgmt_scene import TERRAINS, SceneCatalog, ViewerWindow
from .pgmt_terrain import build_scene
from .pgmt_visualization import SceneOverlay, make_snapshot, reference_display_snapshot
from .policy import TerrainPolicy

REPO = Path(__file__).resolve().parents[7]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--motion", type=Path, default=REPO / "artifacts/pgmt_lafan_native_play/data/named/walk2_subject1.named.npz"
    )
    p.add_argument("--contacts", type=Path, default=REPO / "artifacts/pgmt_lafan_native_play/data/contacts")
    p.add_argument("--terrain", choices=list(TERRAINS), default="box_test" if "box_test" in TERRAINS else "flat")
    add_terrain_file_args(p)
    p.add_argument("--playback-dir", type=Path, help="T3_27 msic-flat adapter directory")
    p.add_argument("--level", type=int, choices=range(10), default=9)
    p.add_argument("--start-frame", type=int, default=1500)
    p.add_argument("--start-xy", type=float, nargs=2)
    p.add_argument("--heading-deg", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--port", type=int, default=6020)
    p.add_argument("--recordings-dir", type=Path)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument(
        "--reset-seconds",
        type=validate_reset_seconds,
        default=0.0,
        help="0 disables timed reset; failure/motion-end/tile-exit resets remain active",
    )
    p.add_argument("--paused", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--steps", type=int, default=0, help="0 plays until closed")
    return p


def main():
    args = parser().parse_args()
    if args.speed <= 0 or args.steps < 0:
        raise ValueError("Speed must be positive and steps nonnegative")
    torch.set_num_threads(1)
    policy = TerrainPolicy(args.checkpoint)
    files = TerrainFiles(args.terrain_file, args.terrain_dir)
    catalog = (
        FileMotionCatalog(args.motion.parent, args.contacts, args.seed, files)
        if files.paths
        else SceneCatalog(args.motion.parent, args.contacts, args.seed)
    )
    if files.initial:
        sim, _, _ = catalog.open_file(
            files.initial,
            policy.env_cfg,
            args.motion,
            args.start_frame,
            args.start_xy,
            args.heading_deg,
            args.reset_seconds,
        )
        model = sim.model
    else:
        level = 0 if args.terrain == "flat" else args.level
        model, _, info = build_scene(args.terrain, level, args.seed, policy.env_cfg["sim"]["dt"])
        sim = PGMTMuJoCo(
            model,
            policy.env_cfg,
            args.motion,
            args.contacts,
            info,
            args.start_frame,
            np.deg2rad(args.heading_deg),
            args.start_xy or (0.0, 0.0),
            absolute_heading=True,
            surface_placement=True,
            reset_seconds=args.reset_seconds,
        )
    directory = args.recordings_dir or (REPO.with_name(REPO.name + "-local") / "recordings" / policy.path.parent.name)
    recorder = VideoRecorder(directory)
    assets = Path(pgmt_visualization.__file__).parent
    dashboard = Dashboard(
        args.port,
        catalog,
        recordings=recorder.directory,
        assets=assets,
        controls_file=Path(__file__).with_name("pgmt_controls.js"),
    )
    print(f"[POLICY] Native PGMT checkpoint {policy.update}: {policy.path}", flush=True)
    print(f"[DASHBOARD] {dashboard.url} · click the map to choose a spawn point", flush=True)
    print("[VIEWER] Single robot; free camera; G reference, H scan, Space pause, R reset", flush=True)
    commands = deque()
    running = True

    def stop(*_):
        nonlocal running
        running = False

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)

    def key(code):
        command = {
            32: "pause",
            82: "reset",
            71: "ghost",
            72: "scan",
            86: "reference_toggle",
            49: "real",
            50: "flat",
            51: "off",
            52: "shuffled",
        }.get(code)
        if command:
            commands.append(command)

    window = None if args.headless else ViewerWindow(model, sim.data, key, sim.root_pos)
    viewer = window.handle if window else None
    overlay = SceneOverlay(sim)
    mode, paused = "real", args.paused
    reference_display = "terrain"
    show_scan = show_ghost = True
    scene_revision = step = 0
    scene_settings = catalog.describe(sim, scene_revision)
    control_status = timer_status = reference_status = last_reset = None
    needs_observation = True
    snapshot = None
    metrics = sim.metrics()
    try:
        while running and (not args.steps or step < args.steps) and (viewer is None or viewer.is_running()):
            started = time.monotonic()
            commands.extend(dashboard.drain())
            while commands:
                command = commands.popleft()
                if isinstance(command, dict):
                    kind = command["command"]
                    if kind == "scene":
                        try:
                            candidate, _, terrain_changed = catalog.build(command["settings"], policy.env_cfg, sim)
                        except (ValueError, OSError, StopIteration) as e:
                            control_status = dict(request_id=command["request_id"], status="error", message=str(e))
                            continue
                        candidate.episodes = sim.episodes + 1
                        if terrain_changed:
                            camera = window.camera() if window else None
                            lookat = viewer.cam.lookat.copy() if viewer else None
                            if window:
                                window.close()
                            window = (
                                None
                                if args.headless
                                else ViewerWindow(
                                    candidate.model, candidate.data, key, candidate.root_pos, camera, lookat
                                )
                            )
                            viewer = window.handle if window else None
                        else:
                            with viewer.lock() if viewer else nullcontext():
                                mujoco.mj_copyData(sim.data, sim.model, candidate.data)
                                candidate.data = sim.data
                        sim, model = candidate, candidate.model
                        overlay = SceneOverlay(sim)
                        scene_revision += 1
                        scene_settings = catalog.describe(sim, scene_revision)
                        paused = command["settings"]["paused"]
                        metrics = sim.metrics()
                        needs_observation = True
                        last_reset = None
                        control_status = dict(
                            request_id=command["request_id"],
                            status="applied",
                            revision=scene_revision,
                            message="已放置并暂停" if paused else "已放置并开始播放",
                        )
                        print(f"[PLACEMENT] {scene_settings}", flush=True)
                    elif kind == "reset_time":
                        if sim.terrain_info["kind"] in files:
                            timer_status = dict(
                                request_id=command["request_id"], status="error", message="文件地形仅手动复位"
                            )
                            continue
                        sim.reset_seconds = command["seconds"]
                        timer_status = dict(
                            request_id=command["request_id"],
                            status="applied",
                            seconds=sim.reset_seconds,
                            message=f"定时重置：{sim.reset_seconds:g} 秒" if sim.reset_seconds else "定时重置已关闭",
                        )
                    elif kind == "reference_display":
                        reference_display = command["mode"]
                        reference_status = dict(
                            request_id=command["request_id"],
                            status="applied",
                            mode=reference_display,
                            message=REFERENCE_DISPLAYS[reference_display],
                        )
                    elif kind in ("record_start", "record_stop"):
                        recorder.request_id = command["request_id"]
                        recorder.error = None
                        try:
                            if kind == "record_start":
                                recorder.start(policy.update, scene_settings["terrain"], scene_settings["level"])
                            else:
                                recorder.stop()
                        except (OSError, RuntimeError) as error:
                            recorder.error = str(error)
                elif command == "pause":
                    paused = not paused
                elif command == "ghost":
                    show_ghost = not show_ghost
                elif command == "scan":
                    show_scan = not show_scan
                elif command == "reference_toggle":
                    reference_display = "source" if reference_display == "terrain" else "terrain"
                elif command in ("reset", "real", "flat", "off", "shuffled"):
                    if command != "reset":
                        mode = command
                    if command == "reset" or sim.terrain_info["kind"] not in files:
                        sim.reset()
                        metrics = sim.metrics()
                        last_reset = None
                    needs_observation = True
            if needs_observation:
                obs = sim.observations()
                result = policy.evaluate(obs, sim.flat_height, sim.action_scale, mode=mode)
                snapshot = make_snapshot(sim, policy, result, obs, metrics, mode, paused, step)
                snapshot["scene"] = scene_settings
                needs_observation = False
            snapshot.update(
                paused=paused,
                control_status=control_status,
                timer_status=timer_status,
                last_reset=last_reset,
                reference_display_status=reference_status,
                reset_seconds=sim.reset_seconds,
                automatic_reset=sim.terrain_info["kind"] not in files,
            )
            snapshot.update(reference_display_snapshot(sim, reference_display, show_ghost))
            if viewer:
                with viewer.lock():
                    overlay.draw(viewer.user_scn, result, show_scan, show_ghost, reference_display)
                viewer.sync()
            try:
                recorder.capture(step * sim.dt, sim, viewer, overlay, result, show_scan, show_ghost, reference_display)
            except (OSError, RuntimeError, ValueError) as error:
                try:
                    recorder.stop()
                except (OSError, RuntimeError) as encoder_error:
                    error = encoder_error
                recorder.error = str(error)
            snapshot["recording"] = recorder.snapshot()
            dashboard.update(snapshot)
            if not paused:
                metrics = sim.step(result["actions"])
                step += 1
                needs_observation = True
                if sim.terrain_info["kind"] not in files and (metrics["failures"] or metrics["timeouts"]):
                    last_reset = dict(
                        step=step,
                        episode=sim.episodes,
                        episode_time_s=metrics["episode_time_s"],
                        reasons=metrics["failures"] + metrics["timeouts"],
                    )
                    sim.reset()
                    metrics = sim.metrics()
            time.sleep(max(0, sim.dt / args.speed - (time.monotonic() - started)))
    finally:
        try:
            recorder.stop()
        except (OSError, RuntimeError) as error:
            print(f"[RECORDING] {error}", flush=True)
        dashboard.close()
        if window:
            window.close()


if __name__ == "__main__":
    main()
