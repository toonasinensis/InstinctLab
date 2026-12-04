import argparse
import ctypes as ct
import hashlib
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..online_mm.motion import MotionMatcher


def heading(row):
    w, x, y, z = row[0, 3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def generate_profile(args):
    profile, output, library, package, names = args
    rng = np.random.default_rng(1203 + profile)
    matcher = MotionMatcher(library, package)
    records = []
    for name in ("mark", "rewind"):
        func = getattr(matcher.lib, "mm_play_" + name)
        func.argtypes = (ct.c_void_p, ct.c_char_p)
        func.restype = ct.c_int

    def bookmark(name):
        if getattr(matcher.lib, "mm_play_" + name)(matcher.handle, matcher.error):
            raise RuntimeError(matcher.error.value.decode())

    def step(speed=0.0, turn=0.0):
        return np.concatenate(matcher.tick((0, speed, turn, 0, 0, 0)), axis=1).astype(np.float32)

    def write(kind, index, rows, stable, **fields):
        name = f"{profile:02}_{kind}_{index:03}"
        windows = np.stack(rows)
        np.savez(output / (name + ".npz"), windows=windows, stable=np.asarray(stable, dtype=bool))
        records.append(dict(name=name, kind=kind, profile=profile, ticks=len(rows), **fields))

    cruise = (0.44, 0.60, 0.76, 0.93)[profile % 4]
    lead_turn = (0, -0.32, 0.32)[profile % 3]

    def axes(t):
        if t < 8:
            return 0, lead_turn
        if profile < 4:
            return cruise, 0
        if profile < 8:
            return np.clip(cruise + 0.25 * np.sin(t / 59 + profile), 0.36, 1), 0
        return (cruise, 0.48, 0.90, 0.64)[(t // 85) % 4], 0

    with matcher.open(names):
        trunk = [np.concatenate(matcher.reset(), axis=1).astype(np.float32)]
        target_yaw = heading(trunk[0])
        fork = 0
        last_x = -1
        for tick in range(1, 1502):
            previous = trunk[-1]
            x = previous[0, 0]
            if 0.75 < x < 8 and x - last_x >= 0.32 and tick % 8 == profile % 8:
                last_x = x
                bookmark("mark")
                continuation = step(*axes(tick))
                bookmark("rewind")
                rows = []
                stable = []
                quiet = 0
                for _ in range(170):
                    row = step()
                    rows.append(row)
                    settled = np.linalg.norm(row[1, :2] - row[0, :2]) * 50 < 0.06
                    quiet = quiet + 1 if settled else 0
                    stable.append(False)
                    if quiet >= 8:
                        break
                brake = float(rows[-1][0, 0] - x)
                brake_ticks = len(rows)
                hold = int(rng.integers(50, 201))
                error = np.angle(np.exp(1j * (target_yaw - heading(rows[-1]))))
                sign = np.sign(error) or 1
                candidates = [(0.0, 0)] + [
                    (direction * sign * 0.55, duration) for duration in (6, 12, 20, 32, 48) for direction in (-1, 1)
                ]
                best = None
                for turn, duration in candidates:
                    bookmark("rewind")
                    for _ in range(brake_ticks):
                        step()
                    trial = [step(turn=turn) for _ in range(duration)]
                    quiet = 0
                    for _ in range(160):
                        row = step()
                        trial.append(row)
                        speed = np.linalg.norm(row[1, :2] - row[0, :2]) * 50
                        quiet = quiet + 1 if speed < 0.045 else 0
                        if quiet >= 12:
                            break
                    hold_rows = [step() for _ in range(hold)]
                    angles = np.array([heading(row) for row in hold_rows])
                    yaw_error = float(np.rad2deg(np.max(np.abs(np.angle(np.exp(1j * (angles - target_yaw)))))))
                    quiet_hold = [np.linalg.norm(row[1, :2] - row[0, :2]) * 50 < 0.06 for row in hold_rows]
                    score = yaw_error + 15 * (1 - np.mean(quiet_hold))
                    if best is None or score < best[0]:
                        best = (score, turn, duration, trial, hold_rows, quiet_hold, yaw_error)
                    if yaw_error <= 4 and np.mean(quiet_hold) >= 0.95:
                        break
                _, turn, duration, trial, hold_rows, quiet_hold, yaw_error = best
                bookmark("rewind")
                for _ in range(brake_ticks):
                    step()
                for _ in range(duration):
                    step(turn=turn)
                for _ in range(len(trial) - duration + hold):
                    check = step()
                if not np.array_equal(check, hold_rows[-1]):
                    raise RuntimeError("Selected stopping branch is not reproducible")
                rows.extend(trial + hold_rows)
                stable.extend([False] * len(trial) + quiet_hold)
                resume_tick = len(rows)
                for t in range(200):
                    rows.append(step(axes(tick + t + 12)[0]))
                    stable.append(False)
                write(
                    "brake",
                    fork,
                    rows,
                    stable,
                    parent_tick=tick - 1,
                    brake_m=brake,
                    hold=hold,
                    resume_tick=resume_tick,
                    max_hold_yaw_deg=yaw_error,
                )
                if fork == 0:
                    for _ in range(180):
                        step()
                    stand = [step() for _ in range(510)]
                    stable_stand = [np.linalg.norm(row[1, :2] - row[0, :2]) * 50 < 0.06 for row in stand]
                    write("stand", 0, stand, stable_stand)
                bookmark("rewind")
                if not np.array_equal(continuation, step(*axes(tick))):
                    raise RuntimeError("Continuation changed across MM snapshot restore")
                trunk.append(continuation)
                fork += 1
            else:
                trunk.append(step(*axes(tick)))
        write("walk", 0, trunk, np.zeros(len(trunk), bool))
    return records


def main():
    parser = argparse.ArgumentParser()
    for key in ("output", "library", "package"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    probe = MotionMatcher(args.library, args.package)
    handle = probe.lib.mm_play_open(bytes(args.package), probe.error)
    if not handle:
        raise RuntimeError(probe.error.value.decode())
    names = [probe.lib.mm_play_joint_name(handle, i).decode() for i in range(probe.lib.mm_play_joint_count(handle))]
    probe.lib.mm_play_close(handle)
    with ProcessPoolExecutor(4) as pool:
        jobs = [(i, args.output, args.library, args.package, names) for i in range(12)]
        groups = list(pool.map(generate_profile, jobs))
    clips = [clip for group in groups for clip in group]
    index = dict(package=args.package.name, fps=50, points=12, joints=names, clips=clips)
    for clip in clips:
        clip["sha256"] = hashlib.sha256((args.output / (clip["name"] + ".npz")).read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"Generated {len(clips)} clips, {sum(c['ticks'] for c in clips)} MM ticks", flush=True)


if __name__ == "__main__":
    main()
