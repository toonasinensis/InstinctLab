"""Launch the single-GPU K02 pretrain or the K04 collector/learner pair on one host."""

import argparse
import datetime
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TASK = "Instinct-PGMT-SuperMimicD0Temporal-G1-Newton-v0"
# The replay bins and six recovery clips depend on exactly this motion order.
NAMES_SHA256 = "92521269ead4e8d145550f0bee0b08d1d9890a7a0d4df0e3519f018041ef512f"


def check_dataset(root):
    rows = json.loads((root / "manifest.json").read_text())["files"]
    names = "".join(row["name"] + "\n" for row in rows)
    if len(rows) != 10040 or hashlib.sha256(names.encode()).hexdigest() != NAMES_SHA256:
        raise ValueError("Expected the K02/K04 manifest in order: LAFAN40 then BONES-SEED div10k")
    for i, row in enumerate(rows):
        name = row["name"]
        if row["dataset"] != ("LAFAN" if i < 40 else "SEED") or row["fps"] != 50 or row["frames"] <= 11:
            raise ValueError(f"Invalid dataset row {i}: {name}")
        for path in (root / "named" / name, root / "contacts" / (name + ".contacts.npz")):
            if not path.is_file():
                raise FileNotFoundError(path)


def check_idle(cards):
    for card in cards:
        cmd = ["nvidia-smi", "-i", card, "--query-compute-apps=pid", "--format=csv,noheader"]
        if subprocess.check_output(cmd, text=True).strip():
            raise RuntimeError(f"GPU {card} is busy, refusing to start")


def run_workers(workers):
    processes = []
    try:
        for command, env, log in workers:
            with log.open("x") as stream:
                proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
            processes.append((proc, log))
        while True:
            active = False
            for proc, log in processes:
                code = proc.poll()
                if code is None:
                    active = True
                elif code:
                    raise RuntimeError(f"Process {proc.pid} exited with status {code}, see {log}")
            if not active:
                return
            time.sleep(0.5)
    finally:
        for proc, _ in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc, _ in processes:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", required=True, help="One physical GPU, or collector,learner e.g. 5,7")
    parser.add_argument("--dataset", type=Path, required=True, help="Root of the mixed LAFAN40 + SEED10K dataset")
    parser.add_argument("--artifacts", type=Path, required=True, help="Artifact root outside the source checkout")
    parser.add_argument("--checkpoint", type=Path, help="Post-warmup K02/K04 model_N.pt, required for a pair")
    parser.add_argument("--max-iterations", type=int, required=True, help="Absolute last iteration, including resume")
    parser.add_argument("--validation", action="store_true", help="Write only to validation/pgmt")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and print both commands without using GPUs")
    args = parser.parse_args()
    cards = args.cards.split(",")
    pair = len(cards) == 2
    if not re.fullmatch(r"\d+(,\d+)?", args.cards) or len(set(map(int, cards))) != len(cards):
        parser.error("Choose one GPU or two distinct GPU indices")
    ckpt = args.checkpoint.absolute() if args.checkpoint else None
    start = 0
    if ckpt:
        match = re.fullmatch(r"model_(\d+)\.pt", ckpt.name)
        if not match or not ckpt.is_file():
            parser.error("Provide an existing model_N.pt")
        start = int(match[1])
    if pair and start < 2000:
        parser.error("The pair needs a post-warmup checkpoint, e.g. K02 model_4000.pt")
    if args.max_iterations <= start:
        parser.error("--max-iterations must exceed the starting iteration")
    data = args.dataset.absolute()
    base = args.artifacts.resolve()
    if base.is_relative_to(REPO):
        parser.error("Choose an artifact root outside this repository")
    check_dataset(data)
    name = f"K04_T6Online_Pair_WM{cards[0]}_Policy{cards[1]}_From{start}" if pair else "K02_T6Online"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run = f"{stamp}__G1_T6Online_LAFAN40_SEED10K_4096_{name}_S42_GPU{''.join(cards)}"
    output = base / ("validation" if args.validation else "runtime") / "pgmt" / run
    root = output if args.validation else base / "pgmt_jin_lafan"
    run_dir = "collector" if args.validation else run
    print(f"Run: {root / run_dir}\nRuntime: {output}", flush=True)
    if not args.dry_run:
        check_idle(cards)
        if (root / run_dir).exists():
            raise FileExistsError(root / run_dir)
        output.mkdir(parents=True, exist_ok=False)
        (output / "run").write_text(str(root / run_dir) + "\n")
    workers = []
    for i, card in enumerate(cards):
        role = "learner" if i else "collector"
        cache = output / "cache" / role
        env = os.environ.copy()
        for key in ("PAIR_ROLE", "PAIR_ROOT", "LOCAL_RANK", "RANK", "WORLD_SIZE"):
            env.pop(key, None)
        env.update(
            CUDA_VISIBLE_DEVICES=card,
            PYTHONPATH=os.pathsep.join([str(REPO / "source/instinctlab"), str(REPO), env.get("PYTHONPATH", "")]),
            PYTHONDONTWRITEBYTECODE="1",
            HYDRA_FULL_ERROR="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
            TRITON_CACHE_DIR=str(cache / "triton"),
            WARP_CACHE_PATH=str(cache / "warp"),
            PGMT_LAFAN_DATA=str(data),
            PGMT_CONTACT_LABELS=str(data / "contacts"),
            PGMT_BOX1M="1",
        )
        command = [
            sys.executable, "-u", "scripts/instinct_rl/train.py", "--task", TASK, "--viz", "none",
            "--num_envs", "4096", "--seed", "42", "--run_name", name,
            "--logroot", str(output if i else root), "--log_dir_name", role if i else run_dir,
            "--max_iterations", str(args.max_iterations),
        ]
        if ckpt:
            command.extend(["--resume", "--load_run", str(ckpt.parent), "--checkpoint", ckpt.name])
        command.extend([
            "env.scene.motion_reference.motion_buffers.LAFAN.motion_names=null",
            "agent.supermimic.policy.critic_residual=true",
            "agent.depth.architecture=t6", "agent.depth.source=online", "agent.depth.frames=48",
        ])
        if pair:
            command.append("agent.supermimic.execution.actor_recompute=false")
            env.update(
                PAIR_AUDIT=str(output), PAIR_ROLE=role, PAIR_SERIAL="1", PAIR_VERIFY="1",
                TORCH_NCCL_ASYNC_ERROR_HANDLING="0", NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo",
                NCCL_P2P_DISABLE="0",
            )
        metadata = json.dumps(dict(command=command, card=card, dataset=str(data), verify=pair), indent=2)
        if args.dry_run:
            print(role, metadata)
        else:
            cache.mkdir(parents=True)
            (output / f"{role}.json").write_text(metadata + "\n")
            workers.append((command, env, output / f"{role}.log"))
    if args.dry_run:
        return
    with tempfile.TemporaryDirectory(prefix="pgmt_pair_", dir="/dev/shm") as exchange:
        for _, env, _ in workers:
            if pair:
                env["PAIR_ROOT"] = exchange
        check_idle(cards)
        run_workers(workers)
    final = root / run_dir / f"model_{args.max_iterations}.pt"
    if not final.is_file():
        raise FileNotFoundError(final)
    print(f"Saved {final}")


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    main()
