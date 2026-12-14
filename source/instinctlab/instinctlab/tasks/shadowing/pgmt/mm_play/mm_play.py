import argparse
import math
import os
import signal
import time
from contextlib import ExitStack, contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def parser():
    args = argparse.ArgumentParser(prog="mm_play", description="Play a T3_27 PGMT checkpoint with live MM in MuJoCo.")
    args.add_argument("--checkpoint", type=Path, required=True)
    args.add_argument("--playback-dir", type=Path, help="T3_27 msic-flat directory (default: beside checkpoint)")
    args.add_argument("--mm-package", type=Path, default=os.environ.get("MM_PACKAGE"))
    args.add_argument("--symmetric-turns", action="store_true", help="Mirror T3_27 pure-turn poses for left turns")
    args.add_argument("--mm-library", type=Path, default=os.environ.get("MM_PLAY_LIBRARY"))
    args.add_argument("--robot-xml", type=Path, help="Override the MJCF in the T3_27 playback directory")
    args.add_argument(
        "--terrain",
        choices=(
            "flat",
            "stairs_up",
            "stairs_down",
            "stairs_up_down",
            "stairs_up_down_9_12",
            "spiral_staircase",
            "escalator",
            "slope_up",
            "slope_down",
        ),
        default="flat",
    )
    args.add_argument("--terrain-file", type=Path, action="append", default=[], metavar="OBJ")
    args.add_argument("--terrain-dir", type=Path, action="append", default=[], metavar="DIRECTORY")
    args.add_argument("--level", type=int, choices=range(10))
    args.add_argument("--seed", type=int, default=42)
    args.add_argument("--start-xy", type=float, nargs=2, metavar=("X", "Y"))
    args.add_argument("--heading-deg", type=float)
    args.add_argument("--scan-mode", choices=("real", "flat", "off", "shuffled"), default="real")
    args.add_argument("--height-source", choices=("truth", "lidar"), default="truth", help="Policy height map source")
    args.add_argument(
        "--velocity-correction", action="store_true", help="Apply XY position feedback to the reference velocity"
    )
    args.add_argument("--reset-seconds", type=float, default=0.0)
    args.add_argument("--speed", type=float, default=1.0)
    args.add_argument("--port", type=int, default=6030, help="Dashboard port in windowed mode (0: auto)")
    args.add_argument("--recordings-dir", type=Path, help="Directory for MP4 clips captured with V")
    args.add_argument("--paused", action="store_true", help="Start the viewer paused")
    args.add_argument("--headless", action="store_true")
    args.add_argument("--steps", type=int, default=0, help="Number of control steps (0: until closed)")
    args.add_argument(
        "--stick",
        nargs=3,
        type=float,
        metavar=("LX", "LY", "RX"),
        help="Fixed normalized stick input for headless verification (default: centered)",
    )
    return args


def load_playback_module(directory, name):
    path = directory / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing T3_27 playback module {path}. Set --playback-dir to an existing msic-flat.")
    spec = spec_from_file_location(f"t3_27_playback_{name}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    cli = parser()
    args = cli.parse_args()
    if not args.mm_package or not args.mm_library:
        cli.error("Use mm_play.sh or provide --mm-package and --mm-library.")
    if not math.isfinite(args.speed) or args.speed <= 0 or args.steps < 0:
        cli.error("--speed must be positive and --steps must be nonnegative.")
    if not math.isfinite(args.reset_seconds) or args.reset_seconds < 0:
        cli.error("--reset-seconds must be finite and nonnegative.")
    if not all(map(math.isfinite, (*(args.start_xy or ()), args.heading_deg or 0.0))):
        cli.error("--start-xy and --heading-deg must be finite.")
    if args.stick and (not args.headless or not all(-1 <= axis <= 1 for axis in args.stick)):
        cli.error("--stick requires --headless and values in [-1, 1].")
    if args.headless and args.paused:
        cli.error("--paused requires the viewer.")
    if not 0 <= args.port <= 65535:
        cli.error("--port must be between 0 and 65535.")

    import torch

    from ..msic.dashboard import Dashboard
    from ..msic.file_terrain import FileTerrainScanner, TerrainFiles
    from ..msic.pgmt_terrain import yaw_rotation
    from ..msic.scene_model import build_scene_model
    from . import escalator, spiral_staircase
    from .dashboard import SCAN_MODES, SceneCatalog, state
    from .motion import CONTROL_DT, NEUTRAL, MotionMatcher
    from .simulation import Simulation
    from .stair_course import STAIR_COURSES, stair_course_layout

    torch.set_num_threads(1)
    checkpoint = args.checkpoint.resolve()
    directory = (args.playback_dir or checkpoint.parent / "msic-flat").resolve()
    policy = load_playback_module(directory, "policy").TerrainPolicy(checkpoint)
    terrain = load_playback_module(directory, "pgmt_terrain")
    cfg = policy.env_cfg
    xml = args.robot_xml or directory / "t3_27.xml"
    files = TerrainFiles(args.terrain_file, args.terrain_dir)
    initial_terrain = files.initial or args.terrain

    @contextmanager
    def simulation(kind, level, start_xy, heading, reset_seconds, height_source, velocity_correction):
        if level is None:
            level = 0 if kind in ("escalator", "spiral_staircase") else 9
        if kind == "spiral_staircase":
            info = spiral_staircase.layout(level)
            start_xy = info["start_xy"] if start_xy is None else start_xy
            heading = info["start_heading"] if heading is None else heading
            info["spawn_height"] = float(spiral_staircase.spawn_heights(start_xy, level))
            model, _, _ = build_scene_model(info, cfg["sim"]["dt"], xml, spiral_staircase.add_staircase)
            rays = terrain.TerrainScanner(model, cfg["height_scan"], {"kind": "flat"}, cfg["heightfield_resolution"])
            scanner = spiral_staircase.StaircaseScanner(rays, model)
        elif kind == "escalator":
            info = escalator.layout(level)
            start_xy = info["start_xy"] if start_xy is None else start_xy
            heading = info["start_heading"] if heading is None else heading
            if any(not lo <= value <= hi for value, (lo, hi) in zip(start_xy, info["spawn_bounds"], strict=True)):
                raise ValueError("请选择当前扶梯入口的平台范围内的起点")
            model, _, _ = build_scene_model(info, cfg["sim"]["dt"], xml, escalator.add_hall)
            rays = terrain.TerrainScanner(model, cfg["height_scan"], {"kind": "flat"}, cfg["heightfield_resolution"])
            scanner = escalator.EscalatorScanner(rays, model)
        elif kind in files:
            surface = files.get(kind)
            start_xy = surface.start_xy if start_xy is None else start_xy
            surface.valid_spawn(start_xy)
            model, _, info = surface.build(kind, cfg["sim"]["dt"], xml)
            base_scan = terrain.TerrainScanner(
                model, cfg["height_scan"], {"kind": "flat"}, cfg["heightfield_resolution"]
            )
            scanner = FileTerrainScanner(surface, model, base_scan.xy)
        else:
            start_xy = (0.0, 0.0) if start_xy is None else start_xy
            if kind in STAIR_COURSES:
                model, _, info = build_scene_model(stair_course_layout(kind), cfg["sim"]["dt"], xml)
                scan_layout = {"kind": "flat"}
            else:
                model, _, info = terrain.build_scene(
                    kind, 0 if kind == "flat" else level, args.seed, cfg["sim"]["dt"], mjcf=xml
                )
                scan_layout = info
            scanner = terrain.TerrainScanner(model, cfg["height_scan"], scan_layout, cfg["heightfield_resolution"])
        matcher_type = MotionMatcher
        if args.symmetric_turns:
            from ..online_mm.symmetric_turn import T3SymmetricTurnMatcher

            matcher_type = T3SymmetricTurnMatcher
        matcher = matcher_type(args.mm_library.resolve(), args.mm_package)
        with matcher.open(policy.joint_names):
            yield Simulation(
                model,
                cfg,
                scanner,
                matcher,
                info,
                start_xy,
                math.radians(heading or 0.0),
                reset_seconds,
                height_source,
                velocity_correction=velocity_correction,
            )

    axes = (*args.stick, 0.0, 0.0, 0.0) if args.stick else NEUTRAL
    mode = args.scan_mode
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)

    print(f"[POLICY] T3_27 PGMT checkpoint {policy.update}: {checkpoint}", flush=True)
    print(
        f"[MM] {args.mm_package} | 50 Hz | {files.labels.get(initial_terrain, initial_terrain)} | height source"
        f" {args.height_source} | scan {mode} | XY velocity correction {'on' if args.velocity_correction else 'off'}",
        flush=True,
    )
    with ExitStack() as resources:
        active = resources.enter_context(ExitStack())
        sim = active.enter_context(
            simulation(
                initial_terrain,
                args.level,
                args.start_xy,
                args.heading_deg,
                args.reset_seconds,
                args.height_source,
                args.velocity_correction,
            )
        )
        window = dashboard = None
        if not args.headless:
            import glfw

            from .recording import WindowRecorder
            from .window import Window

            window = resources.enter_context(Window(sim.model).open())
            window.aim_from_spawn(sim)
            window.paused = args.paused
            project = Path(__file__).resolve().parents[7]
            local = Path(os.environ.get("PGMT_LOCAL_DIR", f"{project}-local"))
            recorder = WindowRecorder(args.recordings_dir or local / "recordings" / "mm_play" / checkpoint.parent.name)
            dashboard = Dashboard(
                args.port,
                SceneCatalog(terrain, args.seed, files),
                recordings=recorder.directory,
                assets=Path(__file__).parent,
            )
            resources.callback(dashboard.close)
            resources.callback(recorder.finish)
            print(f"[DASHBOARD] {dashboard.url}", flush=True)
            print("[INPUT] Hold WASD to move or Q/E to turn. Press V to start or stop recording.", flush=True)
        steps = resets = revision = 0
        control_status = timer_status = height_status = last_reset = None
        interval = CONTROL_DT / args.speed
        deadline = time.monotonic()
        while running and (not args.steps or steps < args.steps):
            buttons = 0
            if window:
                was_paused = window.paused
                restart_clock = False
                glfw.poll_events()
                if glfw.window_should_close(window.window):
                    break
                for command in dashboard.drain():
                    if isinstance(command, str):
                        if command == "reset":
                            window.reset = True
                        elif command in ("pause", "ghost", "scan", "lidar_points"):
                            field = "paused" if command == "pause" else command
                            setattr(window, field, not getattr(window, field))
                        elif command == "velocity_correction":
                            sim.velocity_correction = not sim.velocity_correction
                        elif command in SCAN_MODES:
                            mode = command
                        continue
                    kind, request = command["command"], command["request_id"]
                    if kind in ("record_start", "record_stop"):
                        if (kind == "record_start") != recorder.active:
                            recorder.toggle(policy.update, sim.terrain)
                    elif kind == "height_source":
                        restart_clock = True
                        try:
                            sim.set_height_source(command["source"])
                        except (OSError, ImportError, ValueError, RuntimeError) as error:
                            height_status = dict(request_id=request, status="error", message=str(error))
                        else:
                            height_status = dict(request_id=request, status="applied", message="高程图来源已更新")
                            print(f"[HEIGHT] source={sim.height_source} step={steps}", flush=True)
                    elif kind == "reset_time":
                        if sim.terrain["kind"] in files:
                            timer_status = dict(request_id=request, status="error", message="文件地形仅手动复位")
                            continue
                        sim.reset_seconds = command["seconds"]
                        timer_status = dict(request_id=request, status="applied", message="自动重置时间已更新")
                    elif kind == "scene":
                        restart_clock = True
                        settings = command["settings"]
                        try:
                            with ExitStack() as pending:
                                candidate = pending.enter_context(
                                    simulation(
                                        settings["terrain"],
                                        settings["level"],
                                        (settings["x"], settings["y"]),
                                        settings["heading_deg"],
                                        sim.reset_seconds,
                                        sim.height_source,
                                        sim.velocity_correction,
                                    )
                                )
                                window.set_model(candidate.model)
                                active.close()
                                active.enter_context(pending.pop_all())
                        except (OSError, ValueError, RuntimeError) as error:
                            control_status = dict(request_id=request, status="error", message=str(error))
                            continue
                        sim = candidate
                        window.aim_from_spawn(sim)
                        window.paused = settings["paused"]
                        revision += 1
                        last_reset = None
                        control_status = dict(request_id=request, status="applied", message="场景已应用")
                        print(f"[SCENE] {settings}", flush=True)
                axes, buttons = window.sample()
                if window.reset:
                    restart_clock = True
                    sim.reset()
                    window.reset = False
                    last_reset = None
                    resets += 1
                if window.record_toggle:
                    window.record_toggle = False
                    recorder.toggle(policy.update, sim.terrain)
                if restart_clock or window.paused or was_paused:
                    deadline = time.monotonic()
            if not window or not window.paused:
                obs = sim.observations()
                flat_height = sim.flat_scan_height() if mode == "flat" else 0.0
                action = policy.evaluate(obs, flat_height, sim.scale, mode=mode)["actions"]
                sim.step(action, axes, buttons)
                steps += 1
                reasons = sim.reset_reasons()
                if reasons:
                    print(f"[RESET] step={steps} {' '.join(reasons)}", flush=True)
                    last_reset = dict(step=steps, reasons=reasons)
                    sim.reset()
                    resets += 1
                    deadline = time.monotonic()
            if window:
                window.draw(sim, recorder.label)
                if recorder.active:
                    recorder.capture_window(time.monotonic(), window)
                snapshot = state(
                    sim, window, steps, policy.update, mode, revision, control_status, timer_status, last_reset
                )
                snapshot["recording"] = recorder.snapshot()
                snapshot["height_status"] = height_status
                dashboard.update(snapshot)
            if not args.headless or not args.steps:
                now = time.monotonic()
                deadline = max(deadline + interval, now - 4 * interval)
                time.sleep(max(min(0.001, interval), deadline - now))
        rotation = yaw_rotation(sim.data.xquat[sim.pelvis])
        heading = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
        print(
            f"[DONE] {steps} steps, {resets} resets, pelvis XY {sim.root_pos[:2].round(3).tolist()}, "
            f"heading {heading:.1f}°",
            flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
