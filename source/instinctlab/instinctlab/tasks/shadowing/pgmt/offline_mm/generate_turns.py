import argparse
import hashlib
import json
import numpy as np
import shutil
import tempfile
from pathlib import Path

from ..online_mm.motion import MotionMatcher


def turn_clip(matcher, stick, duration, approach):
    rows = [np.concatenate(matcher.reset(), axis=1).astype(np.float32)]
    start = 100 if approach else 40
    release = start + duration
    for tick in range(1, 495):
        forward = 0.6 if approach and tick < 40 else 0.0
        yaw = stick if start <= tick < release else 0.0
        rows.append(np.concatenate(matcher.tick((0, forward, yaw, 0, 0, 0)), axis=1).astype(np.float32))
    windows = np.stack(rows)
    xy = windows[:, 0, :2]
    w, x, y, z = windows[:, 0, 3:7].T
    heading = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    ticks = np.arange(len(rows))
    neutral = (ticks >= release) | ((ticks < start) & (ticks >= (40 if approach else 0)))
    stable = np.zeros(len(rows), dtype=bool)
    span = 20
    for end in range(span, len(rows)):
        section = slice(end - span, end + 1)
        stable[end] = (
            neutral[section].all()
            and np.rad2deg(np.ptp(heading[section])) <= 2.0
            and np.linalg.norm(np.ptp(xy[section], axis=0)) <= 0.02
        )
    degrees = float(np.rad2deg(heading[release - 1] - heading[start]))
    if -np.sign(stick) * degrees < 3:
        raise ValueError(f"MM did not turn in the commanded direction: {stick=} {degrees=}")
    steady = np.convolve(stable[release:].astype(int), np.ones(20, dtype=int), "valid")
    ends = np.flatnonzero(steady == 20) + release + 20
    ends = ends[ends >= release + 75]
    if not len(ends):
        raise ValueError(f"MM did not settle before the flat episode time limit: {stick=} {duration=} {approach=}")
    end = int(ends[0])
    return windows[:end], stable[:end], dict(turn_start=start, release_tick=release, yaw_change_deg=degrees)


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "output", "library", "package"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads((args.base / "manifest.json").read_text())
    if manifest["package"] != args.package.name or (manifest["fps"], manifest["points"]) != (50, 12):
        raise ValueError("Base packets must match the deployment package and window format")
    if any(c["kind"] == "turn" for c in manifest["clips"]):
        raise ValueError("Base dataset already contains turn clips")
    matcher = MotionMatcher(args.library, args.package)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        dataset = Path(temp) / "packets"
        shutil.copytree(args.base, dataset)
        with matcher.open(manifest["joints"]):
            for stick in (-0.35, 0.35, -0.65, 0.65, -1.0, 1.0):
                for duration, approach in ((100, False), (200, False), (300, False), (150, True)):
                    windows, stable, fields = turn_clip(matcher, stick, duration, approach)
                    name = f"turn_{stick:+.2f}_{duration}"
                    path = dataset / (name + ".npz")
                    np.savez(path, windows=windows, stable=stable)
                    manifest["clips"].append(
                        dict(
                            name=name,
                            kind="turn",
                            ticks=len(stable),
                            stick=stick,
                            approach=approach,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            **fields,
                        )
                    )
        (dataset / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dataset.rename(args.output)


if __name__ == "__main__":
    main()
