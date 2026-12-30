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
    if len(minimum_free) != 4 or min(minimum_free.values()) < 1024:
        raise RuntimeError("Check assigned physical GPU UUIDs and 1 GiB headroom in gpu.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        choices=EXPERIMENTS,
        help="Depth Base v2.0 uses T1-EMA or T6-ONLINE. Controls are T6-EMA and T4-ONLINE.",
    )
    parser.add_argument("--stage", choices=("preflight", "short", "long"), default="preflight")
    parser.add_argument(
        "--execution-profile",
        choices=("base", "p1", "p2a", "cluster1_48g", "cluster4_24g", "p2_cluster1_48g", "p2_cluster4_24g"),
        help="New runs default to p2a. Resume inherits saved settings. Use base for the original matrix.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--logroot", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume-preflight", type=Path, help="Continue a 60-update temporal preflight for 30 updates")
    parser.add_argument(
        "--recompute",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override WM activation recomputation (on in the original matrix, profile default otherwise)",
    )
    parser.add_argument(
        "--fp32-foot",
        action="store_true",
        help="Use the original FP32 raster for comparison",
    )
    parser.add_argument(
        "--single-stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run survival on the actor stream. Use --no-single-stream to overlap it with the actor.",
    )
    parser.add_argument(
        "--deduplicate-replay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Share the last action and retain only recent reward rows without reducing replay capacity.",
    )
    args = parser.parse_args()
    if args.stage == "long" and args.seed is None:
        parser.error("Specify a paired seed for long runs")
    repo = Path(__file__).resolve().parents[2]
    cmd = command(
        args.experiment,
        args.stage,
        42 if args.seed is None else args.seed,
        args.logroot.absolute(),
    )
    profile = args.execution_profile
    if profile is None and not args.resume_preflight:
        profile = "p2a"
    if profile:
        cmd.append(f"agent.execution_profile={profile}")
    if profile != "base":
        for option in ("--run_name", "--logroot"):
            cmd[cmd.index(option) + 1] += "-" + (profile or "resume")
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
    if args.recompute or (args.recompute is None and profile == "base"):
        cmd.append("agent.supermimic.execution.wm_recompute=true")
    elif args.recompute is False:
        cmd.append("agent.supermimic.execution.wm_recompute=false")
    if args.fp32_foot or not args.resume_preflight:
        cmd.append(f"agent.compact_foot_field={str(not args.fp32_foot).lower()}")
    use_profile_stream = args.experiment in ("T1-EMA", "T4-ONLINE", "T6-ONLINE") and profile in (
        "p2a",
        "p2_cluster1_48g",
        "p2_cluster4_24g",
    )
    if args.single_stream is not None or (not args.resume_preflight and not use_profile_stream):
        cmd.append(f"agent.single_stream_survival={str(args.single_stream is not False).lower()}")
    if args.deduplicate_replay is not None:
        cmd.append(f"agent.deduplicate_replay={str(args.deduplicate_replay).lower()}")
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
    if args.execute:
        if args.stage == "preflight":
            preflight(cmd, repo, env)
        else:
            subprocess.run(cmd, cwd=repo, env=env, check=True)


if __name__ == "__main__":
    main()
