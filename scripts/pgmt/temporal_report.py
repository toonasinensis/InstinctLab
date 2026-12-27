"""Aggregate matched offline runs. One observation per seed, architecture and checkpoint."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def aggregate(root, step, seeds, models):
    configs = {}
    points = {}
    schedules = {}
    results = {}
    for path in sorted(root.glob("*/outputs/*/config.json")):
        cfg = json.loads(path.read_text())
        mode, seed = cfg["mode"], cfg["seed"]
        if seed not in seeds or mode not in models:
            continue
        if (mode, seed) in configs:
            raise ValueError(f"Duplicate configuration for {mode}, seed {seed}")
        configs[mode, seed] = cfg
        parent = path.parent
        dest = parent if step == cfg["steps"] else parent / f"step-{step}"
        progress = [json.loads(line) for line in (parent / "progress.jsonl").read_text().splitlines()]
        schedule = [(r["step"], r["sample_sum"]) for r in progress if r["step"] <= step]
        if not schedule or schedule[-1][0] != step or schedule != schedules.setdefault(seed, schedule):
            raise ValueError(f"Missing or unmatched sample checksums for {mode}, seed {seed}, step {step}")
        metrics = json.loads((dest / "metrics.json").read_text())
        for split, group in metrics.items():
            for name, item in group.items():
                count = points.setdefault((split, name), item["points"])
                if count != item["points"] or count <= 0:
                    raise ValueError(f"Mismatched denominator for {split}, {name}")
            for weights in ("online", "ema"):
                values = {
                    key.split("/")[1]: 100 * item["rms"] for key, item in group.items() if key.startswith(weights + "/")
                }
                values["swap_delta"] = values["swap_history"] - values["paired_history"]
                results[mode, seed, split, weights] = values
    if set(configs) != {(mode, seed) for mode in models for seed in seeds}:
        raise ValueError("Incomplete paired matrix")
    for key in ("table", "valid", "windows", "held", "frames_per_update", "splits", "cases", "graph"):
        if len({json.dumps(cfg[key], sort_keys=True) for cfg in configs.values()}) != 1:
            raise ValueError(f"Input mismatch: {key}")
    return results


def summarize(results):
    groups = defaultdict(list)
    for (mode, seed, split, weights), row in results.items():
        groups[mode, split, weights].append(row)
    for (mode, split, weights), rows in groups.items():
        for metric in rows[0]:
            values = [r[metric] for r in rows]
            yield dict(
                mode=mode,
                split=split,
                weights=weights,
                metric=metric,
                seeds=len(values),
                mean_cm=statistics.mean(values),
                sd_cm=statistics.stdev(values) if len(values) > 1 else None,
            )


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, default=500000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--models", nargs="+", default="t0 t1 tmin tpose timg tprop t4 t6".split())
    args = parser.parse_args()
    results = aggregate(args.root, args.step, args.seeds, args.models)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output / "by_seed_cm.csv",
        [dict(mode=m, seed=s, split=g, weights=w, **row) for (m, s, g, w), row in results.items()],
    )
    write_csv(args.output / "summary.csv", list(summarize(results)))
    for mode in args.models:
        for split in ("motion", "terrain", "both"):
            rows = [results[mode, seed, split, "ema"] for seed in args.seeds]
            print(
                mode,
                split,
                *(
                    f"{statistics.mean(r[k] for r in rows):.3f}"
                    for k in ("all", "feet", "history", "history_shape", "swap_delta")
                ),
            )


if __name__ == "__main__":
    main()
