"""python -m instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol {starts,run,summarize,compare,tensorboard}"""

import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="evaluation.protocol", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("starts", help="Generate and validate the frozen start table")
    s.add_argument("--manifest", required=True, type=Path)
    s.add_argument("--output", required=True, type=Path)
    r = sub.add_parser("run", help="Evaluate checkpoints on the start table (needs the simulator)")
    r.add_argument("--task", required=True)
    r.add_argument("--env-config", required=True, type=Path, help="Pinned protocol environment yaml")
    r.add_argument("--starts", required=True, type=Path)
    r.add_argument("--checkpoint", required=True, type=Path, nargs="+")
    r.add_argument("--output", required=True, type=Path, help="One subdirectory per checkpoint is created")
    r.add_argument("--labels", nargs="+", help="Subdirectory names, one per checkpoint (default: checkpoint stems)")
    r.add_argument("--num-envs", type=int, default=1536)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--device")
    r.add_argument("--clips", nargs="+", help="Smoke only: evaluate whole clips by name (not a protocol result)")
    m = sub.add_parser("summarize", help="Weighted scores of one evaluated checkpoint")
    m.add_argument("--starts", required=True, type=Path)
    m.add_argument("--clips", nargs="+", help="Must match the --clips of the run")
    m.add_argument("--runs", required=True, type=Path, nargs="+", help="Checkpoint run directories")
    c = sub.add_parser("compare", help="Paired candidate-vs-baseline decision")
    c.add_argument("--starts", required=True, type=Path)
    c.add_argument("--clips", nargs="+", help="Must match the --clips of the run")
    c.add_argument("--baseline", action="append", nargs="+", required=True, type=Path,
                   help="One occurrence per seed: the checkpoint run directories to average")
    c.add_argument("--candidate", action="append", nargs="+", required=True, type=Path)
    c.add_argument("--gates", nargs="*", help="Non-inferiority gates to apply (default: all in the spec)")
    c.add_argument("--output", type=Path)
    t = sub.add_parser("tensorboard", help="Write per-iteration scalars for a series of checkpoint runs")
    t.add_argument("--starts", required=True, type=Path)
    t.add_argument("--clips", nargs="+", help="Must match the --clips of the run")
    t.add_argument("--logdir", required=True, type=Path)
    t.add_argument("--runs", required=True, type=Path, nargs="+", help="Checkpoint run directories of one training run")
    args = p.parse_args(argv)

    from . import report, scoring, starts

    if args.command == "starts":
        rows, meta = starts.build(args.manifest)
        starts.write(rows, meta, args.output)
        print(json.dumps(meta, indent=2))
        return
    rows, table_meta = starts.read(args.starts)
    rows = starts.subset(rows, args.clips)
    if args.command == "run":
        run(args, rows)
        return
    layout = scoring.Layout(rows)
    if args.command == "summarize":
        for d in args.runs:
            meta, raw = report.load_run(d, table_meta, args.clips)
            s = report.summary(layout, raw)
            (d / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
            print(d, json.dumps({k: s[k]["nr"]["sqrt"] for k in ("S1", "S2", "HS")}),
                  json.dumps({k: s[k]["success"]["sqrt"] for k in ("S1", "S2", "HS")}))
    elif args.command == "compare":
        def arm(groups):
            out, metas = [], []
            for group in groups:
                loaded = [report.load_run(d, table_meta, args.clips) for d in group]
                metas += [m for m, _ in loaded]
                out.append([r for _, r in loaded])
            return out, metas

        base, bm = arm(args.baseline)
        cand, cm = arm(args.candidate)
        for key in ("config_fingerprint", "initial_state_sha256", "num_envs", "seed", "device", "cases"):
            values = {m[key] for m in bm + cm}
            if len(values) != 1:
                raise SystemExit(f"Runs differ in {key}: {values}; results are not comparable")
        verdict, table = report.compare(layout, base, cand, gates=args.gates)
        text = json.dumps(dict(verdict=verdict, table=table), indent=2)
        if args.output:
            args.output.write_text(text + "\n")
        print(text)
    elif args.command == "tensorboard":
        runs = []
        for d in args.runs:
            meta, raw = report.load_run(d, table_meta, args.clips)
            runs.append((meta["iteration"], report.summary(layout, raw)))
        report.write_tensorboard(layout, runs, args.logdir)


def run(args, rows):
    import torch

    from isaaclab.app import launch_simulation

    from ..config import EvaluationConfig, prepare_config
    from .run import environment_overrides, evaluate

    args.output.mkdir(parents=True, exist_ok=True)
    settings = EvaluationConfig(
        task=args.task,
        checkpoint=args.checkpoint[0],
        env_config=args.env_config,
        output=args.output,
        environment=environment_overrides(args.num_envs, args.seed),
    )
    cfg = prepare_config(settings)
    # The training task staggers the first episode (initial_time_out); protocol episodes always get the full horizon.
    if getattr(cfg.terminations, "initial_time_out", None) is not None:
        cfg.terminations.initial_time_out = None
    if args.device:
        cfg.sim.device = args.device
    torch.set_num_threads(2)
    with launch_simulation(cfg, dict(device=cfg.sim.device, visualizer="none")):
        import gymnasium as gym

        import instinctlab.tasks  # noqa: F401
        from instinctlab.utils.wrappers.instinct_rl import InstinctRlVecEnvWrapper

        env = InstinctRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
        try:
            labels = args.labels or [Path(cp).stem for cp in args.checkpoint]
            if len(labels) != len(args.checkpoint) or len(set(labels)) != len(labels):
                raise SystemExit("--labels must give one unique name per checkpoint")
            outputs = [args.output / label for label in labels]
            evaluate(env, rows, args.checkpoint, outputs, args.seed, clips=args.clips)
        finally:
            env.close()


if __name__ == "__main__":
    main()
