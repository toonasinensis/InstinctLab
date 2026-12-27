"""python -m instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol
{starts,run,selfcheck,summarize,compare,repeat,stability,calibrate,tensorboard}"""

import argparse
import json
from pathlib import Path


def _dump(path, obj):
    from .report import jsonable

    text = json.dumps(obj, indent=2, default=jsonable)
    if path:
        Path(path).write_text(text + "\n")
    return text


def main(argv=None, *, evaluator=None):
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
        q.add_argument("--spawn-height-mode", choices=("legacy", "collision"), help="Override the pinned spawn rule")
        q.add_argument("--clips", nargs="+", help="Screening only: evaluate whole clips by name")

    r = sub.add_parser("run", help="One execution per checkpoint on one replicate (needs the simulator)")
    sim_args(r)
    r.add_argument("--actor-weights", choices=("ema", "online"), default="ema")
    r.add_argument("--encoder-weights", choices=("ema", "online"), default="ema")
    r.add_argument("--replicate", type=int, required=True, help="0 = unperturbed (main), 1 = 1 cm spawn offset")
    r.add_argument("--checkpoint", required=True, type=Path, nargs="+")
    r.add_argument("--output", required=True, type=Path, help="One fresh subdirectory per checkpoint is created")
    r.add_argument("--labels", nargs="+", help="Subdirectory names, one per checkpoint (default: checkpoint stems)")
    k = sub.add_parser("selfcheck", help="Noise / first-action invariance check on one batch (needs the simulator)")
    sim_args(k)
    k.add_argument("--checkpoint", required=True, type=Path, nargs="+", help="Run order, e.g. A A B A")
    k.add_argument("--labels", required=True, nargs="+")
    k.add_argument("--noise-mode", nargs="+", help="Per run: keyed-uniform-v1 (default) or global")
    k.add_argument("--inject", type=int, nargs=3, metavar=("RUN", "ENV", "STEP"), help="Reset one env mid-run")
    k.add_argument("--steps", type=int, default=50)
    k.add_argument("--output", required=True, type=Path)

    def table_args(q, executions=True):
        q.add_argument("--starts", required=True, type=Path)
        q.add_argument("--output", type=Path)
        if executions:
            q.add_argument(
                "--executions",
                type=int,
                default=None,
                help="Executions per checkpoint (default: the protocol's main count; 1 = single-run debug)",
            )

    m = sub.add_parser("summarize", help="Main scores, per-execution scores, diagnostics, breakdowns")
    table_args(m)
    m.add_argument("--runs", required=True, type=Path, nargs="+", help="Execution directories (grouped by checkpoint)")
    m.add_argument("--historical", action="store_true", help="Describe pre-v1.2 runs one by one (never comparable)")
    c = sub.add_parser("compare", help="Paired candidate-vs-baseline comparison")
    table_args(c)
    c.add_argument("--mode", choices=("screening", "formal"), default="screening")
    c.add_argument("--budget", type=int, help="Formal: training budget; groups must hold its last 3 checkpoints")
    c.add_argument(
        "--baseline",
        action="append",
        nargs="+",
        required=True,
        type=Path,
        help="One occurrence per training seed: all execution directories of that seed's checkpoints",
    )
    c.add_argument("--candidate", action="append", nargs="+", required=True, type=Path)
    c.add_argument("--gates", nargs="*", help="Screening only: non-inferiority gates to apply (default all)")
    e = sub.add_parser("repeat", help="Execution-to-execution diagnostics of checkpoints (two executions each)")
    table_args(e, executions=False)
    e.add_argument("--runs", required=True, type=Path, nargs="+")
    e.add_argument("--allow-replicate-mix", action="store_true", help="Pair replicate 0 with replicate 1 position-wise")
    st = sub.add_parser("stability", help="Two independent main comparisons of the same baseline and candidate")
    table_args(st, executions=False)
    for name in ("baseline", "candidate", "baseline2", "candidate2"):
        st.add_argument(f"--{name}", required=True, type=Path, nargs="+")
    cal = sub.add_parser("calibrate", help="Repeat-tolerance calibration from >= 3 executions per checkpoint")
    table_args(cal, executions=False)
    cal.add_argument("--runs", required=True, type=Path, nargs="+")
    t = sub.add_parser("tensorboard", help="Write per-iteration scalars for a series of checkpoints")
    table_args(t)
    t.add_argument("--logdir", required=True, type=Path)
    t.add_argument("--runs", required=True, type=Path, nargs="+")
    for cmd in (m, c, t):
        cmd.add_argument(
            "--phase-data", type=Path, help="Rebuild phase labels from named/ and contacts/ for an existing table"
        )
    for cmd in (m, c, e, st, t):
        cmd.add_argument("--calibration", type=Path, help="Validated calibrate JSON matching this device and table")
    args = p.parse_args(argv)

    from . import phases, report, scoring, spec, starts

    if args.command == "starts":
        rows, meta = starts.build(args.manifest)
        index = phases.build(rows, meta, args.manifest.parent)
        starts.write(rows, meta, args.output)
        _dump(args.output / "motion_phases.json", index)
        print(json.dumps({k: v for k, v in meta.items() if k != "clip_output_sha256"}, indent=2))
        return
    table, table_meta = starts.read(args.starts)
    if args.command in ("run", "selfcheck"):
        if table_meta["version"] != spec.VERSION:
            raise SystemExit("Archived tables are for analysis only. Generate a v1.3 table with starts.")
        run(args, table, table_meta, evaluator=evaluator)
        return

    if args.command in ("summarize", "compare", "tensorboard"):
        index_file = args.starts / "motion_phases.json"
        if args.phase_data:
            phases.attach(table, table_meta, phases.build(table, table_meta, args.phase_data))
        elif index_file.exists():
            phases.attach(table, table_meta, json.loads(index_file.read_text()))
        elif table_meta["version"] == spec.VERSION:
            raise SystemExit("Missing motion_phases.json. Supply --phase-data with named/ and contacts/.")

    calibration_path = getattr(args, "calibration", None)
    calibration = json.loads(calibration_path.read_text()) if calibration_path else None
    if calibration_path and (not isinstance(calibration, dict) or getattr(args, "historical", False)):
        raise ValueError("Expected a calibration object for current runs only")

    def load_runs(dirs):
        loaded = [report.load_run(d, table, table_meta) for d in dirs]
        if calibration is not None:
            report.checked_tolerances(calibration, [m for m, _, _ in loaded])
        return loaded

    def load_units(dirs, executions=None):
        loaded = load_runs(dirs)
        report.check_comparable([m for m, _, _ in loaded])
        return report.units(loaded, executions or spec.MAIN_EXECUTIONS)

    def summarize(unit):
        return report.summary(scoring.Layout(unit["rows"]), unit["raws"], tolerances=tol)

    tol = calibration.get("proposal") if calibration is not None else None

    if args.command == "summarize":
        out = {}
        if args.historical:
            for d in args.runs:
                meta, raw, rows = report.load_run(d, table, table_meta, strict=False)
                rows = rows or starts.subset(table, meta.get("clips"), meta.get("replicate"))
                if len(rows) != len(raw["reward"]):
                    raise SystemExit(f"{d}: historical run cannot be matched to this table")
                s = report.summary(scoring.Layout(rows), [raw])
                s["historical"] = bool(meta.get("historical"))
                out[str(d)] = s
        else:
            for u in load_units(args.runs, args.executions):
                s = summarize(u)
                s["checkpoint"], s["iteration"] = u["checkpoint"], u["iteration"]
                s["execution_ids"] = [m["execution_id"] for m in u["meta"]]
                s["replicate"] = u["meta"][0]["replicate"]
                out[f"{u['checkpoint']}#replicate{s['replicate']}"] = s
        _dump(args.output, out)
        print(
            _dump(
                None,
                {
                    k: {q: dict(nr=v[q]["nr"]["sqrt"], success=v[q]["success"]["sqrt"]) for q in scoring.FULL_SUITES}
                    for k, v in out.items()
                },
            )
        )
    elif args.command == "compare":
        executions = args.executions or spec.MAIN_EXECUTIONS
        base = [load_units(g, executions) for g in args.baseline]
        cand = [load_units(g, executions) for g in args.candidate]
        verdict, tab = report.compare(
            scoring.Layout(base[0][0]["rows"]),
            base,
            cand,
            mode=args.mode,
            budget=args.budget,
            gates=args.gates,
            tolerances=tol,
        )
        print(_dump(args.output, dict(verdict=verdict, table=tab)))
    elif args.command == "repeat":
        loaded = load_runs(args.runs)
        groups = report.by_checkpoint(loaded)
        out = {}
        for items in groups.values():
            if len(items) != 2:
                raise SystemExit("repeat needs exactly two executions per checkpoint")
            (ma, ra, rows_a), (mb, rb, rows_b) = items
            report.check_independent([ma, mb])
            if args.allow_replicate_mix:

                def start_keys(rows):
                    return [(r["clip"], r["frame"], r["terrain"], r["level"]) for r in rows]

                if start_keys(rows_a) != start_keys(rows_b):
                    raise SystemExit("Replicates do not line up start by start")
            else:
                report.check_comparable([ma, mb])
            layout = scoring.Layout(rows_a)
            out[f"{ma['checkpoint']}#r{ma['replicate']}-r{mb['replicate']}"] = dict(
                consistency=report.execution_consistency(layout, [ra, rb], tolerances=tol),
                diagnostics=report.diagnostics(layout, ra, rb),
                execution_ids=[ma["execution_id"], mb["execution_id"]],
            )
        print(_dump(args.output, out))
    elif args.command == "stability":

        def one_unit(name):
            units = load_units(getattr(args, name))
            if len(units) != 1:
                raise ValueError(f"stability requires exactly one checkpoint for {name}")
            return units[0]

        first = [one_unit("baseline"), one_unit("candidate")]
        second = [one_unit("baseline2"), one_unit("candidate2")]
        metas = [m for u in first + second for m in u["meta"]]
        report.check_comparable(metas)
        report.check_independent(metas)
        out = report.stability(scoring.Layout(first[0]["rows"]), first, second, tolerances=tol)
        print(_dump(args.output, out))
    elif args.command == "calibrate":
        loaded = load_runs(args.runs)
        metas = [m for m, _, _ in loaded]
        report.check_comparable(metas)
        report.check_independent(metas)
        groups = report.by_checkpoint(loaded)
        unit_list = [
            dict(checkpoint=items[0][0]["checkpoint"], raws=[r for _, r, _ in items]) for items in groups.values()
        ]
        out = report.calibrate(scoring.Layout(loaded[0][2]), unit_list)
        out.update(report.calibration_checks(out, metas))
        out["execution_ids"] = {
            items[0][0]["checkpoint"]: [m["execution_id"] for m, _, _ in items] for items in groups.values()
        }
        print(_dump(args.output, out))
    elif args.command == "tensorboard":
        runs = [(u["iteration"], summarize(u)) for u in load_units(args.runs, args.executions)]
        tag = "eval_v1_3" if table_meta["version"] == spec.VERSION else "eval_v1_2"
        report.write_tensorboard(runs, args.logdir, tag=tag)


def run(args, table, table_meta, *, evaluator=None):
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
        environment=environment_overrides(args.num_envs, args.eval_seed, args.spawn_height_mode),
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
            run_meta = dict(
                table_sha256=table_meta["table_sha256"],
                clips=sorted(args.clips) if args.clips else None,
                replicate=replicate,
            )
            if evaluator is None:
                evaluator = evaluate
            evaluator(
                env,
                rows,
                args.checkpoint,
                [args.output / label for label in labels],
                args.eval_seed,
                run_meta,
                actor_weights=args.actor_weights,
                encoder_weights=args.encoder_weights,
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
