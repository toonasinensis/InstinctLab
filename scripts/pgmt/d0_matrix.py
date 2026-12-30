"""Print the four-GPU command. Run only the selected experiment with --execute."""

import argparse
import csv
import json
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

TEMPORAL = {
    f"{mode}-{source}": (mode.lower(), source.lower())
    for mode in ("T0", "T1", "TMIN", "TPOSE", "T4", "T6")
    for source in ("EMA", "ONLINE")
}
EXPERIMENTS = (
    *TEMPORAL,
    "H",
    "D0-A50",
    "D0-B50",
    "D0-A10",
    "D0-B10",
    "D0-C10",
    "D0-A10-Full",
    "D0-D10",
    "D0-B10-LN",
    "D0-C10-LN",
    "D0-D10-LN",
    "D0-J10-LN",
)


def command(experiment, stage, seed, output):
    suffix = "" if experiment == "H" else experiment.replace("-", "")
    overrides = []
    if experiment in TEMPORAL:
        suffix = "D0Temporal"
        architecture, source = TEMPORAL[experiment]
        frames = {"t4": 52, "t6": 48}.get(architecture, 32)
        overrides = [
            f"agent.depth.architecture={architecture}",
            f"agent.depth.source={source}",
            f"agent.depth.frames={frames}",
        ]
    task = f"Instinct-PGMT-SuperMimic{suffix}-G1-Newton-v0"
    name = f"pgmt-lafan40-{experiment.lower()}-{stage}-s{seed}"
    iterations = {"preflight": 60, "short": 10000, "long": 50000}[stage]
    return [
        sys.executable,
        "-u",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=4",
        "scripts/instinct_rl/train.py",
        "--task",
        task,
        "--num_envs",
        "4096",
        "--max_iterations",
        str(iterations),
        "--seed",
        str(seed),
        "--viz",
        "none",
        "--run_name",
        name,
        "--log_dir_name",
        "train",
        "--logroot",
        str(output / name),
        "env.scene.motion_reference.motion_buffers.LAFAN.motion_names=null",
        *overrides,
        *(
            ["agent.save_interval=60", "agent.flat_warmup_updates=30"]
            if stage == "preflight"
            else ["agent.save_interval=1000"]
        ),
    ]


def verify_hoi_resume(cmd, root, target, rows):
    """Compare each phase's zero-update snapshot with the exact input checkpoint on CPU."""
    import torch

    scratch = "agent.hoi_scratch=true" in cmd
    source = None
    if "--resume" in cmd:
        source = Path(cmd[cmd.index("--load_run") + 1]) / cmd[cmd.index("--checkpoint") + 1]
    start = int(source.stem.split("_")[-1]) if source else 0
    endpoints = ((0, 60), (60, 90)) if scratch else ((50000, 50060), (50060, 50090))
    if (start, target) not in endpoints:
        raise RuntimeError("Unexpected HOI preflight endpoints")
    rows = [r for r in rows if r.get("actor_updates", 0) > start]
    if len(rows) != target - start or rows[-1]["actor_updates"] != target:
        raise RuntimeError("Incomplete HOI update sequence")
    old = torch.load(source, map_location="cpu", weights_only=True) if source else None
    new = torch.load(root / "train/initial.pt", map_location="cpu", weights_only=True)

    def exact(a, b, field):
        if torch.is_tensor(a):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True, msg=field)
        elif isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for k in a:
                exact(a[k], b[k], f"{field}.{k}")
        elif isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                exact(x, y, f"{field}.{i}")
        elif isinstance(a, (dict, tuple, list)) or a != b:
            raise RuntimeError(f"Restore mismatch: {field}")

    if new["supermimic"]["iteration"] != start:
        raise RuntimeError("Unexpected initial iteration")
    if old is not None:
        for key in ("policy", "normalizers", "world_model", "iteration", "learner_round", "collection_steps"):
            exact(new["supermimic"][key], old["supermimic"][key], key)
        exact(new["depth"], old["depth"], "depth")
        if scratch:
            for prev, current in zip(old["supermimic"]["rank_states"], new["supermimic"]["rank_states"], strict=True):
                for key, value in prev["environment"].items():
                    if key.startswith("hoi_ada_"):
                        exact(current["environment"][key], value, key)
    del old
    final = torch.load(root / f"train/model_{target}.pt", map_location="cpu", weights_only=True)
    payload = final["supermimic"]
    contract = payload["contract"]
    if (
        contract != new["supermimic"]["contract"]
        or not contract["hoi_protocol"]["preflight"]
        or payload["iteration"] != target
        or len(payload["rank_states"]) != 4
        or final["depth"]["version"] <= new["depth"]["version"]
    ):
        raise RuntimeError("HOI preflight state or protocol mismatch")
    for module in (
        payload["policy"]["actor"],
        payload["policy"]["value"],
        payload["world_model"]["model"],
        final["depth"]["online"],
    ):
        if any(not torch.isfinite(t).all() for t in module.values() if torch.is_tensor(t)):
            raise RuntimeError("Non-finite HOI weights")
    print(f"Exact restored state, 4 ranks, finite weights, updates {start} -> {target}", flush=True)
    arm = contract["depth"]["hoi"]
    if scratch:
        protocol = contract["hoi_protocol"]
        if protocol["version"] != 3 or protocol["source"] != "scratch":
            raise RuntimeError("Expected isolated scratch preflight")
        if arm == "r1-ada":
            for rank in payload["rank_states"]:
                for key in ("level", "pending", "history"):
                    if not torch.isfinite(rank["environment"]["hoi_ada_" + key]).all():
                        raise RuntimeError("Invalid Ada state")
            if not any("HOI/ada_supported" in r["metrics"] for r in rows):
                raise RuntimeError("Missing Ada reduction")
            for key in ("mask", "imagined_mask"):
                if not 0 < statistics.mean(r["metrics"]["HOI/" + key] for r in rows[-25:]) < 0.55:
                    raise RuntimeError("Missing adaptive exposure")
    if arm == "r1-cl" and scratch and start == 0:
        # Check collection against its clock. Replay still holds earlier episodes at this point.
        for i, row in enumerate(rows):
            m = row["metrics"]
            tick = i * 50000 // 60
            rate = max(0, min(400, (tick - 5000) // 50)) / 1000
            cap = 15 + max(0, min(30, (tick - 5000) * 30 // 20000))
            if abs(m["HOI/target_rate"] - rate) > 1e-6 or m["HOI/target_cap"] != cap:
                raise RuntimeError("Incorrect compressed CL clock")
            if i <= 6 and (m["HOI/mask"] or m["HOI/imagined_mask"]):
                raise RuntimeError("Unexpected mask before CL starts")
        recent = [r["metrics"] for r in rows[-25:]]
        observed = statistics.mean(m["HOI/mask"] for m in recent)
        replay = statistics.mean(m["HOI/imagined_mask"] for m in recent)
        print("CL full-strength collection / mixed-age replay", observed, replay, flush=True)
        if not 0.33 <= observed <= 0.47 or not 0 < replay < 0.50:
            raise RuntimeError("Missing CL transition in collection or replay")
        return
    if arm == "r1" or (scratch and arm != "r1-ada"):
        probability = {"r0-n": 0.0, "r1-lite": 0.2}.get(arm, 0.4)
        recent = [row["metrics"] for row in rows[-25:]]
        for name, expected in (
            ("mask", probability),
            ("nominal", 0.8),
            ("mask_only", probability * 0.2),
            ("imagined_mask", probability),
            ("imagined_nominal", 0.8),
        ):
            rate = statistics.mean(m["HOI/" + name] for m in recent)
            print("HOI", name, rate, flush=True)
            if not abs(rate - expected) <= 0.07:
                raise RuntimeError(f"Unexpected {name} fraction: {rate}")
        if arm == "r1-cl" and any(m["HOI/target_cap"] != 45 or abs(m["HOI/target_rate"] - 0.4) > 1e-6 for m in recent):
            raise RuntimeError("CL curriculum did not resume at full strength")
        if not probability and any(m["HOI/mask"] or m["HOI/imagined_mask"] for m in recent):
            raise RuntimeError("Unexpected mask in Nominal")
        if probability and not all(m["HOI/imagined_area"] > 0 and m["HOI/effective_area"] > 0 for m in recent):
            raise RuntimeError("Missing effective HOI exposure")


def preflight(cmd, repo, env):
    """Sample whole-card use, including Newton and NCCL, outside the training process."""
    root = Path(cmd[cmd.index("--logroot") + 1])
    root.mkdir(parents=True, exist_ok=True)
    trace = root / "gpu.csv"
    if trace.exists() or (root / "train").exists():
        raise FileExistsError(f"Use a fresh preflight output directory: {root}")
    # CUDA_VISIBLE_DEVICES can remap a subset of a larger node. Resolve devices in
    # a short-lived process so that the monitor itself never holds a CUDA context.
    query = (
        "import torch; print(','.join('GPU-'+str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-') for i"
        " in range(4)))"
    )
    uuids = subprocess.check_output([cmd[0], "-c", query], env=env, text=True).strip().splitlines()[-1]
    monitor = [
        "nvidia-smi",
        "-i",
        uuids,
        "--query-gpu=timestamp,index,uuid,memory.used,memory.total",
        "--format=csv,nounits,noheader",
        "-lms",
        "100",
    ]
    with trace.open("x") as output:
        proc = subprocess.Popen(monitor, stdout=output)
        try:
            subprocess.run(cmd, cwd=repo, env=env, check=True)
        finally:
            proc.terminate()
            proc.wait()
    minimum_free = {}
    with trace.open() as f:
        for row in csv.reader(f):
            if len(row) != 5 or not row[-1].strip().isdigit():
                continue
            _, index, uuid, used, total = row
            key = (index.strip(), uuid.strip())
            minimum_free[key] = min(minimum_free.get(key, int(total)), int(total) - int(used))
    print("Minimum free MiB per visible device", minimum_free)
    with (root / "train" / "metrics.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    recent = [r["metrics"] for r in rows if r.get("actor_updates", 0) > 35]
    target = int(cmd[cmd.index("--max_iterations") + 1])
    if len(recent) < 25 or not (root / "train" / f"model_{target}.pt").is_file():
        raise RuntimeError("Missing post-transition updates or final checkpoint")
    recent = recent[-25:]
    if "agent.hoi_preflight=true" in cmd:
        verify_hoi_resume(cmd, root, target, rows)
    if "D0Temporal" in cmd[cmd.index("--task") + 1]:
        for row in recent:
            if not all(
                0 < row[key] < float("inf") for key in ("Depth/grad", "Depth/height_mse", "Depth/supervised_frames")
            ):
                raise RuntimeError("Missing or nonfinite temporal reconstruction")
        if "--resume" in cmd and recent[-1]["Depth/version"] <= 60:
            raise RuntimeError("Encoder version did not advance from the restored checkpoint")
    for key in ("wm", "actor", "critic"):
        if not recent[-1].get("Performance/cuda_graph_" + key):
            raise RuntimeError(f"Missing {key} graph")
    depth = "SuperMimicD0" in cmd[cmd.index("--task") + 1]
    if "D0J10LN" in cmd[cmd.index("--task") + 1]:
        if not all(m.get("Depth/aux_gradient_norm", 0) > 0 for m in recent):
            raise RuntimeError("Missing J10 reconstruction gradient")
    if any(v in cmd[cmd.index("--task") + 1] for v in ("D0D10", "D0J10LN")):
        if not all(m.get("Encoder/encoder_gradient_norm", 0) > 0 for m in recent):
            raise RuntimeError("Missing policy gradient to the D10 encoder")
        depth = False  # D10 has no separate visual optimizer or graph.
    if recent[-1]["Curriculum/flat_warmup"] or (depth and not recent[-1].get("Depth/visual_graph")):
        raise RuntimeError("Missing terrain switch or visual graph")
    if "D0A10Full" in cmd[cmd.index("--task") + 1]:
        if any(m["Depth/stale_fraction"] != 0 or m["Depth/fresh_targets"] <= 0 for m in recent):
            raise RuntimeError("Full replay must supervise fresh targets without age rejection")
    print(
        "Mean milliseconds, last 25 updates",
        1000 * statistics.mean(r["Performance/iteration_seconds"] for r in recent),
    )
    if len(minimum_free) != 4 or min(minimum_free.values()) < (2048 if "agent.hoi_scratch=true" in cmd else 1024):
        raise RuntimeError("Check assigned physical GPU UUIDs and required headroom in gpu.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        choices=EXPERIMENTS,
        help="New T6-ONLINE preflight and long runs default to R1-lite. Other architectures are unchanged.",
    )
    parser.add_argument("--stage", choices=("preflight", "short", "long"), default="preflight")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--logroot", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--hoi", choices=("r0", "r0-n", "r1", "r1-lite", "r1-cl", "r1-ada"))
    parser.add_argument("--no-hoi", action="store_true", help="Use the previous unaugmented matrix path")
    parser.add_argument("--hoi-scratch", action="store_true", help="From-scratch T6 recipe, no v2 migration")
    parser.add_argument("--hoi-from", type=Path, help="Migrate this v2 50k file or resume an existing HOI run")
    parser.add_argument("--hoi-resume", action="store_true", help="Strict same-arm HOI resume, no migration")
    parser.add_argument("--resume-preflight", type=Path, help="Continue a 60-update temporal preflight for 30 updates")
    parser.add_argument(
        "--recompute",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recompute imagined WM activations for all six groups by default on 24 GiB cards",
    )
    parser.add_argument(
        "--fp32-foot",
        action="store_true",
        help="Use the original FP32 raster for comparison",
    )
    parser.add_argument(
        "--single-stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Serialize sparse survival on the actor stream",
    )
    args = parser.parse_args()
    if args.stage == "long" and args.seed is None:
        parser.error("Specify a paired seed for long runs")
    if args.no_hoi and (args.hoi or args.hoi_scratch or args.hoi_resume or args.hoi_from):
        parser.error("--no-hoi cannot be combined with HOI options")
    # Default only new T6 jobs. Migration and resume must specify the original recipe.
    if (
        args.experiment == "T6-ONLINE"
        and args.stage in ("preflight", "long")
        and (args.hoi is None or args.hoi_scratch)
        and not (args.no_hoi or args.hoi_from or args.hoi_resume or args.resume_preflight)
    ):
        args.hoi_scratch = True
        args.hoi = args.hoi or "r1-lite"
        if args.seed is None:
            args.seed = 42
    repo = Path(__file__).resolve().parents[2]
    cmd = command(
        args.experiment,
        args.stage,
        42 if args.seed is None else args.seed,
        args.logroot.absolute(),
    )
    if args.hoi_scratch:
        if (
            args.experiment != "T6-ONLINE"
            or args.stage not in ("long", "preflight")
            or args.seed is None
            or args.hoi in (None, "r0")
            or args.resume_preflight
            or bool(args.hoi_from) != args.hoi_resume
        ):
            parser.error("Scratch needs T6-ONLINE --seed N --stage preflight|long --hoi ARM. Resume with both flags.")
        name = f"hoi05-scratch-{args.hoi}-s{args.seed}"
        cmd.extend(("agent.hoi_scratch=true", f"agent.depth.hoi={args.hoi}", "agent.depth.depth_mode=near"))
        if args.stage == "preflight":
            name += "-pf30" if args.hoi_resume else "-pf60"
            cmd.append("agent.hoi_preflight=true")
            cmd[cmd.index("--max_iterations") + 1] = "90" if args.hoi_resume else "60"
        if args.hoi_resume:
            path = args.hoi_from.resolve()
            if not path.is_file() or (args.stage == "preflight" and path.name != "model_60.pt"):
                parser.error("Provide an existing matching scratch checkpoint (model_60.pt for preflight)")
            cmd[cmd.index("--task") : cmd.index("--task")] = [
                "--resume",
                "--load_run",
                str(path.parent),
                "--checkpoint",
                path.name,
            ]
        target = args.logroot.absolute() / name
        if args.execute and (target / "train").exists():
            parser.error("Use a new --logroot to avoid overwriting a previous scratch run")
        cmd[cmd.index("--run_name") + 1] = name
        cmd[cmd.index("--logroot") + 1] = str(target)
    elif args.hoi in ("r1-cl", "r1-ada"):
        parser.error("CL and Ada require --hoi-scratch")
    elif args.hoi or args.hoi_from or args.hoi_resume:
        if (
            not args.hoi
            or not args.hoi_from
            or args.resume_preflight
            or args.stage not in ("long", "preflight")
            or args.seed is None
            or args.experiment != "T6-ONLINE"
        ):
            parser.error("Use T6-ONLINE --stage preflight|long --seed N --hoi ARM --hoi-from FILE")
        path = args.hoi_from.resolve()
        if not path.is_file() or (not args.hoi_resume and path.name != "model_50000.pt"):
            parser.error("Provide a v2 model_50000.pt or --hoi-resume with an existing HOI checkpoint")
        name = f"hoi05-{args.hoi}-s{args.seed}"
        check = args.stage == "preflight"
        if check:
            # Keep the released terrain schedule, including flat_warmup_updates, on both resumes.
            cmd = command(args.experiment, "long", args.seed, args.logroot.absolute())
            cmd.append("agent.hoi_preflight=true")
            if args.hoi_resume and path.name != "model_50060.pt":
                parser.error("A preflight restart requires model_50060.pt")
            name += "-pf30" if args.hoi_resume else "-pf60"
        target = args.logroot.absolute() / name
        if args.execute and (target / "train").exists():
            parser.error("Use a new --logroot to avoid overwriting a previous HOI run")
        cmd[cmd.index("--max_iterations") + 1] = ("50090" if args.hoi_resume else "50060") if check else "60000"
        cmd[cmd.index("--run_name") + 1] = name
        cmd[cmd.index("--logroot") + 1] = str(target)
        cmd[cmd.index("--task") : cmd.index("--task")] = [
            "--resume",
            "--load_run",
            str(path.parent),
            "--checkpoint",
            path.name,
        ]
        cmd.extend((f"agent.depth.hoi={args.hoi}", "agent.depth.depth_mode=near"))
        if not args.hoi_resume:
            cmd.append("agent.hoi_migrate=true")
    if args.resume_preflight:
        path = args.resume_preflight.resolve()
        if args.stage != "preflight" or args.experiment not in TEMPORAL or path.name != "model_60.pt":
            parser.error("Expected an isolated temporal preflight model_60.pt")
        cmd[cmd.index("--max_iterations") + 1] = "90"
        cmd[cmd.index("--task") : cmd.index("--task")] = [
            "--resume",
            "--load_run",
            str(path.parent),
            "--checkpoint",
            path.name,
        ]
    if args.recompute:
        cmd.append("agent.supermimic.execution.wm_recompute=true")
    if not args.fp32_foot:
        cmd.append("agent.compact_foot_field=true")
    if args.single_stream:
        cmd.append("agent.single_stream_survival=true")
    env = os.environ.copy()
    alloc = "PYTORCH_ALLOC_CONF" if "PYTORCH_ALLOC_CONF" in env else "PYTORCH_CUDA_ALLOC_CONF"
    if "expandable_segments" not in env.get(alloc, ""):
        env[alloc] = (env.get(alloc, "") + ",expandable_segments:True").lstrip(",")
    env["PYTHONPATH"] = str(repo / "source/instinctlab") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")
    print(
        shlex.join(
            [
                "env",
                alloc + "=" + env[alloc],
                "PYTHONPATH=" + env["PYTHONPATH"],
                "TORCH_NCCL_ASYNC_ERROR_HANDLING=" + env["TORCH_NCCL_ASYNC_ERROR_HANDLING"],
                *cmd,
            ]
        ),
        flush=True,
    )
    if args.stage != "preflight":
        if args.execute:
            subprocess.run(cmd, cwd=repo, env=env, check=True)
        return
    if args.execute:
        preflight(cmd, repo, env)
    if args.hoi and not args.hoi_resume:
        # A fresh torchrun in the same four-GPU allocation. Only continue after all checks pass.
        second = cmd.copy()
        if args.hoi_scratch:
            second[second.index("--max_iterations") + 1] = "90"
            second[second.index("--task") : second.index("--task")] = [
                "--resume",
                "--load_run",
                str(target / "train"),
                "--checkpoint",
                "model_60.pt",
            ]
        else:
            second.remove("agent.hoi_migrate=true")
            second[second.index("--max_iterations") + 1] = "50090"
            second[second.index("--load_run") + 1] = str(target / "train")
            second[second.index("--checkpoint") + 1] = "model_50060.pt"
        second[second.index("--run_name") + 1] = name.removesuffix("-pf60") + "-pf30"
        second[second.index("--logroot") + 1] = str(target.with_name(second[second.index("--run_name") + 1]))
        print(shlex.join(second), flush=True)
        if args.execute:
            preflight(second, repo, env)


if __name__ == "__main__":
    main()
