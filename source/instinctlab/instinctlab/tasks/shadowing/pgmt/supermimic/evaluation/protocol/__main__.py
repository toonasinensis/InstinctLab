"""python -m instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol
{starts,run,summarize,compare,repeat,tensorboard,selfcheck}"""

import argparse
import json
from pathlib import Path


def _dump(path, obj):
    text = json.dumps(obj, indent=2, default=str)
    if path:
        Path(path).write_text(text + "\n")
    return text


def main(argv=None):
    p = argparse.ArgumentParser(prog="evaluation.protocol", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("starts", help="Generate and validate the frozen start table")
    s.add_argument("--manifest", required=True, type=Path)
    s.add_argument("--output", required=True, type=Path)

    def sim_args(q):
        q.add_argument("--task", required=True)
        q.add_argument("--env-config", required=True, type=Path, help="Pinned protocol environment yaml")
        q.add_argument("--starts", required=True, type=Path)
        q.add_argument("--num-envs", type=int, default=1536)
        q.add_argument("--eval-seed", type=int, default=42, help="Evaluation RNG seed (not the training seed)")
        q.add_argument("--device")
        q.add_argument("--clips", nargs="+", help="Screening only: evaluate whole clips by name")

    r = sub.add_parser("run", help="Evaluate checkpoints on one replicate of the start table (needs the simulator)")
    sim_args(r)
    r.add_argument("--replicate", type=int, required=True, help="0 = unperturbed (main table), 1 = 1 cm spawn offset")
    r.add_argument("--checkpoint", required=True, type=Path, nargs="+")
    r.add_argument("--output", required=True, type=Path, help="One subdirectory per checkpoint is created")
    r.add_argument("--labels", nargs="+", help="Subdirectory names, one per checkpoint (default: checkpoint stems)")
    k = sub.add_parser("selfcheck", help="Noise / first-action invariance check on one batch (needs the simulator)")
    sim_args(k)
    k.add_argument("--checkpoint", required=True, type=Path, nargs="+", help="Run order, e.g. A A B A")
    k.add_argument("--labels", required=True, nargs="+")
    k.add_argument("--noise-mode", nargs="+", help="Per run: keyed-uniform-v1 (default) or global")
    k.add_argument("--inject", type=int, nargs=3, metavar=("RUN", "ENV", "STEP"), help="Reset one env mid-run")
    k.add_argument("--steps", type=int, default=50)
    k.add_argument("--output", required=True, type=Path)

    def table_args(q):
        q.add_argument("--starts", required=True, type=Path)
        q.add_argument("--output", type=Path)

    m = sub.add_parser("summarize", help="Weighted scores and breakdowns of evaluated checkpoints")
    table_args(m)
    m.add_argument("--runs", required=True, type=Path, nargs="+")
    m.add_argument("--historical", action="store_true", help="Allow runs without v1.1 metadata (descriptive only)")
    c = sub.add_parser("compare", help="Paired candidate-vs-baseline comparison")
    table_args(c)
    c.add_argument("--mode", choices=("screening", "formal"), default="screening")
    c.add_argument("--budget", type=int, help="Formal: training budget; the groups must hold its last 3 checkpoints")
    c.add_argument("--baseline", action="append", nargs="+", required=True, type=Path,
                   help="One occurrence per training seed: that seed's checkpoint run directories")
    c.add_argument("--candidate", action="append", nargs="+", required=True, type=Path)
    c.add_argument("--gates", nargs="*", help="Screening only: non-inferiority gates to apply (default all)")
    e = sub.add_parser("repeat", help="Same-input repeat (or perturbed replicate) of the same model; or stability")
    table_args(e)
    e.add_argument("--first", required=True, type=Path, nargs="+", help="Run dir, or baseline and candidate run dirs")
    e.add_argument("--second", required=True, type=Path, nargs="+", help="Their repeats, same order")
    e.add_argument("--allow-replicate-mix", action="store_true", help="Compare replicate 0 against replicate 1")
    t = sub.add_parser("tensorboard", help="Write per-iteration scalars for a series of checkpoint runs")
    table_args(t)
    t.add_argument("--logdir", required=True, type=Path)
    t.add_argument("--runs", required=True, type=Path, nargs="+")
    args = p.parse_args(argv)

    from . import report, scoring, starts

    if args.command == "starts":
        rows, meta = starts.build(args.manifest)
        starts.write(rows, meta, args.output)
        print(json.dumps({k: v for k, v in meta.items() if k != "clip_output_sha256"}, indent=2))
        return
    table, table_meta = starts.read(args.starts)
    if args.command in ("run", "selfcheck"):
        run(args, table, table_meta)
        return

    def load(d, strict=True):
        return report.load_run(d, table, table_meta, strict=strict)

    if args.command == "summarize":
        out = {}
        for d in args.runs:
            meta, raw, rows = load(d, strict=not args.historical)
            if rows is None:
                rows = starts.subset(table, meta.get("clips"), meta.get("replicate"))
                if len(rows) != len(raw["reward"]):
                    raise SystemExit(f"{d}: historical run cannot be matched to this table")
            s = report.summary(scoring.Layout(rows), raw)
            s["historical"] = bool(meta.get("historical"))
            (Path(d) / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
            out[str(d)] = {k: dict(nr=s[k]["nr"]["sqrt"], success=s[k]["success"]["sqrt"]) for k in scoring.FULL_SUITES}
            out[str(d)]["HS-Cross"] = dict(nr=s["HS-Cross"]["nr"], success=s["HS-Cross"]["success"])
        print(_dump(args.output, out))
    elif args.command == "compare":
        def arm(groups):
            raws, metas, rows = [], [], None
            for group in groups:
                loaded = [load(d) for d in group]
                metas.append([m for m, _, _ in loaded])
                raws.append([r for _, r, _ in loaded])
                rows = rows or loaded[0][2]
            return raws, metas, rows

        base, bm, rows = arm(args.baseline)
        cand, cm, _ = arm(args.candidate)
        verdict, tab = report.compare(scoring.Layout(rows), base, cand, bm, cm, mode=args.mode, budget=args.budget,
                                      gates=args.gates)
        print(_dump(args.output, dict(verdict=verdict, table=tab)))
    elif args.command == "repeat":
        if len(args.first) != len(args.second) or len(args.first) not in (1, 2):
            raise SystemExit("--first/--second: one run each, or baseline and candidate each")
        first = [load(d) for d in args.first]
        second = [load(d) for d in args.second]
        for a, b in zip(first, second):
            if a[0]["checkpoint_sha256"] != b[0]["checkpoint_sha256"]:
                raise SystemExit("A repeat must use the same checkpoint")
            keys = report.MATCH if not args.allow_replicate_mix else ("table_sha256", "clips", "cases", "eval_seed",
                                                                       "num_envs", "config_fingerprint")
            for key in keys:
                if a[0][key] != b[0][key]:
                    raise SystemExit(f"Repeat inputs differ in {key}")
            for key in report.SYSTEM_MATCH:
                if a[0]["system"].get(key) != b[0]["system"].get(key):
                    raise SystemExit(f"Repeat inputs differ in system.{key}")
        if len(first) == 2:
            report.check_comparable([first[0][0], first[1][0]])
            report.check_comparable([second[0][0], second[1][0]])
        layout = scoring.Layout(first[0][2])
        if args.allow_replicate_mix:
            # Replicates share (clip, frame, terrain, level) order but not case ids: compare position-wise.
            for a, b in zip(first, second):
                ka = [(r["clip"], r["frame"], r["terrain"], r["level"]) for r in a[2]]
                kb = [(r["clip"], r["frame"], r["terrain"], r["level"]) for r in b[2]]
                if ka != kb:
                    raise SystemExit("Replicates do not line up start by start")
        if len(first) == 1:
            out = report.repeatability(layout, first[0][1], second[0][1])
        else:
            out = report.stability(layout, [first[0][1], second[0][1]], [first[1][1], second[1][1]])
        print(_dump(args.output, out))
    elif args.command == "tensorboard":
        runs = []
        for d in args.runs:
            meta, raw, rows = load(d)
            runs.append((meta["iteration"], report.summary(scoring.Layout(rows), raw)))
        report.write_tensorboard(runs, args.logdir)


def run(args, table, table_meta):
    import torch

    from isaaclab.app import launch_simulation

    from ..config import EvaluationConfig, prepare_config
    from . import noise, starts
    from .run import environment_overrides, evaluate, selfcheck

    replicate = getattr(args, "replicate", 0)
    rows = starts.subset(table, args.clips, replicate)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = EvaluationConfig(
        task=args.task,
        checkpoint=args.checkpoint[0],
        env_config=args.env_config,
        output=args.output,
        environment=environment_overrides(args.num_envs, args.eval_seed),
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
            if len(labels) != len(args.checkpoint):
                raise SystemExit("--labels must give one name per checkpoint")
            if args.command == "selfcheck":
                modes = args.noise_mode or [noise.MODE] * len(labels)
                plan = list(zip(labels, args.checkpoint, modes))
                selfcheck(env, rows, plan, args.eval_seed, args.steps, args.inject, args.output)
                return
            if len(set(labels)) != len(labels):
                raise SystemExit("--labels must be unique")
            run_meta = dict(table_sha256=table_meta["table_sha256"], clips=sorted(args.clips) if args.clips else None,
                            replicate=replicate)
            evaluate(env, rows, args.checkpoint, [args.output / label for label in labels], args.eval_seed, run_meta)
        finally:
            env.close()


if __name__ == "__main__":
    main()
