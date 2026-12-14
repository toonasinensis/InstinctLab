import argparse
import hashlib
import json
import numpy as np
import shutil
import tempfile
from pathlib import Path

from ..online_mm.motion import MotionMatcher


def stable_neutral(xy, heading, neutral):
    stable = np.zeros(len(xy), dtype=bool)
    span = 20
    for end in range(span, len(xy)):
        section = slice(end - span, end + 1)
        stable[end] = (
            neutral[section].all()
            and np.rad2deg(np.ptp(heading[section])) <= 2.0
            and np.linalg.norm(np.ptp(xy[section], axis=0)) <= 0.02
        )
    return stable


def turn_clip(matcher, stick, duration, approach, start=None, reverse=False, short_taps=False):
    rows = [np.concatenate(matcher.reset(), axis=1).astype(np.float32)]
    if start is None:
        start = 100 if approach else 40
    forward_end = start - 50 if short_taps else 40
    release = start + duration * (1 + reverse)
    for tick in range(1, 499 if short_taps else 495):
        forward = 0.6 if approach and tick < forward_end else 0.0
        yaw = stick if start <= tick < release else 0.0
        if reverse and start + duration <= tick < release:
            yaw = -stick
        rows.append(np.concatenate(matcher.tick((0, forward, yaw, 0, 0, 0)), axis=1).astype(np.float32))
    windows = np.stack(rows)
    xy = windows[:, 0, :2]
    w, x, y, z = windows[:, 0, 3:7].T
    heading = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    ticks = np.arange(len(rows))
    neutral = (ticks >= release) | ((ticks < start) & (ticks >= (forward_end if approach else 0)))
    stable = stable_neutral(xy, heading, neutral)
    degrees = float(np.rad2deg(heading[release - 1] - heading[start]))
    if not short_taps and -np.sign(stick) * degrees < 3:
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
    parser.add_argument("--short-turns", action="store_true")
    parser.add_argument("--symmetric-turns", action="store_true")
    parser.add_argument(
        "--episode-mixture", nargs=6, type=float, metavar=("WALK", "STAND", "STAIRS", "TOP", "BOTTOM", "TURN")
    )
    args = parser.parse_args()
    if args.episode_mixture and (
        not all(0 <= p <= 1 for p in args.episode_mixture)
        or not np.isclose(sum(args.episode_mixture), 1, rtol=0, atol=1e-9)
    ):
        parser.error("Episode probabilities must lie in [0, 1] and sum to one")
    if args.symmetric_turns and not args.short_turns:
        parser.error("--symmetric-turns requires --short-turns")
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads((args.base / "manifest.json").read_text())
    if manifest["package"] != args.package.name or (manifest["fps"], manifest["points"]) != (50, 12):
        raise ValueError("Base packets must match the deployment package and window format")
    if any(c["kind"] == "turn" for c in manifest["clips"]):
        raise ValueError("Base dataset already contains turn clips")
    matcher_type = MotionMatcher
    if args.symmetric_turns:
        from ..online_mm.symmetric_turn import T3SymmetricTurnMatcher

        matcher_type = T3SymmetricTurnMatcher
        manifest["turn_reference_symmetry"] = "t3_27_sagittal"
    matcher = matcher_type(args.library, args.package)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        dataset = Path(temp) / "packets"
        shutil.copytree(args.base, dataset)
        if args.short_turns:
            manifest["episode_mixture"] = [0.15, 0.15, 0.20, 0.15, 0.15, 0.20]
            manifest["turn_reference_adapter_sha256"] = hashlib.sha256(args.library.read_bytes()).hexdigest()
            cases = [
                (stick, duration, approach, start, reverse)
                for start, approach in ((40, False), (76, False), (110, True))
                for stick in (-1.0, 1.0, -0.5, 0.5)
                for duration, reverse in ((25, False), (50, False), (100, False), (200, False), (60, True))
            ]
        else:
            cases = [
                (stick, duration, approach, 100 if approach else 40, False)
                for stick in (-0.35, 0.35, -0.65, 0.65, -1.0, 1.0)
                for duration, approach in ((100, False), (200, False), (300, False), (150, True))
            ]
        if args.episode_mixture is not None:
            manifest["episode_mixture"] = args.episode_mixture
        with matcher.open(manifest["joints"]):
            for stick, duration, approach, start, reverse in cases:
                windows, stable, fields = turn_clip(
                    matcher, stick, duration, approach, start, reverse, args.short_turns
                )
                prefix = f"turn_{start}" if args.short_turns else "turn"
                name = f"{prefix}_{stick:+.2f}_{duration}"
                if args.short_turns:
                    fields["reverse_tick"] = start + duration if reverse else None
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
