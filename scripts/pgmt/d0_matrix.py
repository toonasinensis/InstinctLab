"""Print the four-GPU command. Run only the selected experiment with --execute."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

EXPERIMENTS = ("H", "D0-A50", "D0-B50", "D0-A10", "D0-B10", "D0-C10")


def command(experiment, stage, seed, output):
    suffix = "" if experiment == "H" else experiment.replace("-", "")
    task = f"Instinct-PGMT-SuperMimic{suffix}-G1-Newton-v0"
    name = f"pgmt-lafan40-{experiment.lower()}-{stage}-s{seed}"
    iterations = 10000 if stage == "short" else 50000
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
        "agent.save_interval=1000",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--stage", choices=("short", "long"), default="short")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--logroot", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--recompute",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recompute imagined WM activations for all six groups by default on 24 GiB cards",
    )
    args = parser.parse_args()
    if args.stage == "long" and args.seed is None:
        parser.error("Specify a paired seed for long runs")
    repo = Path(__file__).resolve().parents[2]
    cmd = command(args.experiment, args.stage, 42 if args.seed is None else args.seed, args.logroot.absolute())
    if args.recompute:
        cmd.append("agent.supermimic.execution.wm_recompute=true")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo / "source/instinctlab") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")
    print(
        shlex.join(
            [
                "env",
                "PYTHONPATH=" + env["PYTHONPATH"],
                "TORCH_NCCL_ASYNC_ERROR_HANDLING=" + env["TORCH_NCCL_ASYNC_ERROR_HANDLING"],
                *cmd,
            ]
        ),
        flush=True,
    )
    if args.execute:
        subprocess.run(cmd, cwd=repo, env=env, check=True)


if __name__ == "__main__":
    main()
