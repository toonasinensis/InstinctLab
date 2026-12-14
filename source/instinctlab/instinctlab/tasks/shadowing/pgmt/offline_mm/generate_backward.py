import argparse
import hashlib
import json
import numpy as np
import shutil
import tempfile
from pathlib import Path

from ..online_mm.motion import MotionMatcher
from .generate_turns import stable_neutral


def backward_clip(matcher, stick, start, duration):
    release = start + duration
    rows = [np.concatenate(matcher.reset(), axis=1)]
    for tick in range(1, release + 240):
        axes = (0, stick if start <= tick < release else 0, 0, 0, 0, 0)
        rows.append(np.concatenate(matcher.tick(axes), axis=1))
    windows = np.asarray(rows, dtype=np.float32)
    xy = windows[:, 0, :2]
    w, x, y, z = windows[:, 0, 3:7].T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    facing = np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
    travel = -(np.diff(xy, axis=0) * facing[:-1]).sum(-1)[start:release].sum()
    ticks = np.arange(len(rows))
    stable = stable_neutral(xy, yaw, (ticks < start) | (ticks >= release))
    settled = np.convolve(stable[release:].astype(int), np.ones(20, dtype=int), "valid")
    ends = release + 20 + np.flatnonzero(settled == 20)
    ends = ends[ends >= release + 75]
    if not np.isfinite(windows).all() or travel < 0.10 or not len(ends):
        raise ValueError(f"Invalid backward trajectory: {stick=}, {start=}, {duration=}, {travel=}")
    return windows[: ends[0]], stable[: ends[0]], float(travel)


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "output", "library", "package"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--probability", type=float, default=0.05)
    args = parser.parse_args()
    manifest = json.loads((args.base / "manifest.json").read_text())
    mixture = manifest["episode_mixture"]
    if len(mixture) != 6 or not 0 < args.probability < mixture[0]:
        parser.error("Allocate backward resets from a six-role dataset's flat walking probability")
    digest = hashlib.sha256(args.library.read_bytes()).hexdigest()
    if (manifest["fps"], manifest["points"], manifest["package"], manifest["turn_reference_adapter_sha256"]) != (
        50,
        12,
        args.package.name,
        digest,
    ) or manifest.get("turn_reference_symmetry"):
        raise ValueError("Expected stock turn packets with the same adapter and MM package")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matcher = MotionMatcher(args.library, args.package)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        dataset = Path(temporary) / "packets"
        shutil.copytree(args.base, dataset)
        with matcher.open(manifest["joints"]):
            for stick in (-0.4, -0.7, -1.0):
                for start in (40, 85):
                    for duration in (100, 200):
                        windows, stable, travel = backward_clip(matcher, stick, start, duration)
                        name = f"backward_{stick:.2f}_{start}_{duration}"
                        path = dataset / (name + ".npz")
                        np.savez(path, windows=windows, stable=stable)
                        manifest["clips"].append(
                            dict(
                                kind="backward",
                                name=name,
                                stick=stick,
                                backward_start=start,
                                release_tick=start + duration,
                                ticks=len(stable),
                                body_backward_m=travel,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            )
                        )
        mixture[0] -= args.probability
        mixture.append(args.probability)
        (dataset / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dataset.rename(args.output)


if __name__ == "__main__":
    main()
