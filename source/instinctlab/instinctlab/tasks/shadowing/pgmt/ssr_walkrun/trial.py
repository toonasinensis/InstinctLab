"""Walk/run PGMT training with explicit size, execution and resume settings."""

import argparse
import copy
import gymnasium as gym
import hashlib
import json
import torch
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.io import dump_yaml

from instinctlab.utils import instinct_rl_cli as cli

from .runner import SSRRunner

TASK = "Instinct-PGMT-SSRWalkRun-G1-Newton-v0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=1000000000)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--policy-batch", type=int)
    parser.add_argument("--wm-batch", type=int)
    parser.add_argument("--wm-updates", type=int)
    parser.add_argument("--execution", choices=("none", "selective", "chain"))
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", help="Strict same-recipe SSR checkpoint continuation.")
    parser.add_argument("--ssr-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.out.exists() and not args.resume:
        parser.error("An existing output directory requires strict --resume")
    if args.iterations < 1 or args.num_envs < 8:
        parser.error("Use positive iterations and at least eight environments for holdout")
    env_cfg, agent = cli.resolve_train_cfg(TASK, [])
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent.seed = args.seed
    env_cfg.sim.device = agent.device = args.device or "cuda:0"
    agent.supermimic = copy.deepcopy(agent.supermimic)
    if args.policy_batch is not None:
        agent.supermimic["policy"]["batch_size"] = args.policy_batch
    if args.wm_batch is not None:
        agent.supermimic["world_model"]["batch_size"] = args.wm_batch
    if args.wm_updates is not None:
        agent.supermimic["world_model"]["num_batches"] = args.wm_updates
    if args.execution is not None:
        agent.supermimic["execution"].update(compile=args.execution, cuda_graph=args.execution != "none")
    agent.ssr = dict(agent.ssr, weight=args.ssr_weight)
    agent.max_iterations, agent.save_interval = args.iterations, args.save_interval
    args.out.mkdir(parents=True, exist_ok=args.resume)
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    record_path = args.out / (f"resume_{timestamp}.json" if args.resume else "experiment.json")
    params_dir = args.out / "params"
    if args.resume:
        params_dir = params_dir / f"resume_{timestamp}"
    record = dict(
        started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        task=TASK,
        parent_checkpoint=str(args.checkpoint),
        initialization="strict SSR resume" if args.resume else "changed-data warm start, not exact resume",
        parent_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        iterations=args.iterations,
        num_envs=args.num_envs,
        status="initializing",
        changes=dict(
            motions="walk/run only",
            ssr_weight=args.ssr_weight,
            predictor="real-replay supervised updates every 10 policy rounds",
            execution=agent.supermimic["execution"],
            policy_batch=agent.supermimic["policy"]["batch_size"],
            wm_batch=agent.supermimic["world_model"]["batch_size"],
            wm_updates=agent.supermimic["world_model"]["num_batches"],
        ),
    )
    record_path.write_text(json.dumps(record, indent=2))
    with launch_simulation(env_cfg, args):
        from instinctlab.utils.wrappers.instinct_rl.vecenv_wrapper import InstinctRlVecEnvWrapper

        env = InstinctRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg))
        runner = SSRRunner(env, agent.to_dict(), str(args.out), agent.device)
        if args.resume:
            runner.load(args.checkpoint)
        else:
            runner.initialize_filtered_experiment(args.checkpoint)
        record.update(
            status="running",
            motions=runner.motion_files,
            parent_iteration=runner.current_learning_iteration,
            policy_input=runner.actor.__class__.__name__,
            height_scan=env_cfg.height_scan,
            predictor_input_dim=runner.guidance.model.cfg.input_dim,
            ssr_imagination_batch_size=runner.wm_env.ssr_imagination_batch_size,
            policy_cuda_graph=runner.policy_learner.capture_status,
            wm_cuda_graph=agent.supermimic["execution"]["cuda_graph"],
            motion_frames=int(runner.command.label_lengths.sum()),
            data_sha256={
                Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for path in runner.command.motion._all_motion_files
            },
        )
        dump_yaml(str(params_dir / "env.yaml"), env_cfg)
        dump_yaml(str(params_dir / "agent.yaml"), agent)
        record_path.write_text(json.dumps(record, indent=2))
        print("SSR_WALKRUN_READY", json.dumps(record), flush=True)
        try:
            runner.learn(args.iterations)
            path = args.out / "final.pt"
            runner.save(path)
            before = {k: v.detach().clone() for k, v in runner.guidance.model.state_dict().items()}
            runner.load(path)
            if not all(torch.equal(before[k], v) for k, v in runner.guidance.model.state_dict().items()):
                raise AssertionError("Predictor changed after strict checkpoint reload")
            record.update(
                status="complete",
                ended_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                final_iteration=runner.current_learning_iteration,
                final_checkpoint=str(path),
                predictor_updates=runner.guidance.updates,
                predictor_active=float(runner.guidance.active),
                predictor_metrics=runner.guidance.metrics,
                checkpoint_reload=True,
            )
            print("SSR_WALKRUN_COMPLETE", json.dumps(record), flush=True)
        except Exception as error:
            record.update(status="failed", error=repr(error))
            raise
        finally:
            record_path.write_text(json.dumps(record, indent=2))
            env.close()


if __name__ == "__main__":
    main()
