"""SSR v3 PGMT training on the plain walk/jog/run subset; from scratch unless --checkpoint is given."""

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

from .runner import SSRRunnerV3

TASK = "Instinct-PGMT-SSRv3-WalkRunPlain-G1-Newton-v0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Omit to train from scratch; with --resume, strict continuation"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=1000000000)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--policy-batch", type=int)
    parser.add_argument("--wm-batch", type=int)
    parser.add_argument("--wm-updates", type=int)
    parser.add_argument("--execution", choices=("none", "selective", "chain"))
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", help="Strict same-recipe SSR checkpoint continuation.")
    parser.add_argument("--ssr-weight", type=float, default=2.0)
    parser.add_argument("--progress-reward", choices=("off", "stairs", "all"), default="off")
    parser.add_argument(
        "--require-center-exit",
        action="store_true",
        help="Require an inside-to-outside crossing of the central 1 m square before promotion on every terrain.",
    )
    parser.add_argument("--seed", type=int, default=42)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.out.exists() and not args.resume:
        parser.error("An existing output directory requires strict --resume")
    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")
    if args.iterations < 1 or args.num_envs < 8:
        parser.error("Use positive iterations and at least eight environments for holdout")
    env_cfg, agent = cli.resolve_train_cfg(TASK, [])
    if args.require_center_exit:
        motion = env_cfg.commands.motion
        motion.off_platform_half_width = 0.5
        motion.curriculum_off_platform_steps = 0
        motion.curriculum_require_center_exit = True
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
    agent.progress_reward = dict(
        agent.progress_reward, enabled=args.progress_reward != "off", all_terrains=args.progress_reward == "all"
    )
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
        parent_checkpoint=str(args.checkpoint) if args.checkpoint else None,
        initialization=(
            "strict SSR resume"
            if args.resume
            else "changed-data warm start, not exact resume" if args.checkpoint else "from scratch"
        ),
        parent_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        iterations=args.iterations,
        num_envs=args.num_envs,
        status="initializing",
        changes=dict(
            motions="walk_run_plain subset (walk/jog/run, no stylised motions)",
            curriculum=(
                "max_level_resample_motion_end_exit_all_v3"
                if env_cfg.commands.motion.curriculum_require_center_exit
                else "time_out or motion_end counts as completion (max_level_resample_motion_end_v2)"
            ),
            curriculum_require_center_exit=env_cfg.commands.motion.curriculum_require_center_exit,
            off_platform_half_width=env_cfg.commands.motion.off_platform_half_width,
            progress_reward=agent.progress_reward,
            ssr="v3: penalty form, 2.5cm support raster, swing sigma floor, soft stance",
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
        runner = SSRRunnerV3(env, agent.to_dict(), str(args.out), agent.device)
        if args.resume:
            runner.load(args.checkpoint)
        elif args.checkpoint:
            runner.initialize_filtered_experiment(args.checkpoint)
        record.update(
            status="running",
            motion_count=len(runner.motion_files),
            parent_iteration=runner.current_learning_iteration,
            policy_input=runner.actor.__class__.__name__,
            height_scan=env_cfg.height_scan,
            predictor_input_dim=runner.guidance.model.cfg.input_dim,
            ssr_imagination_batch_size=runner.wm_env.ssr_imagination_batch_size,
            policy_cuda_graph=runner.policy_learner.capture_status,
            wm_cuda_graph=agent.supermimic["execution"]["cuda_graph"],
            motion_frames=int(runner.command.label_lengths.sum()),
            manifest=str(env_cfg.scene.motion_reference.motion_buffers["LAFAN"].manifest),
        )
        dump_yaml(str(params_dir / "env.yaml"), env_cfg)
        dump_yaml(str(params_dir / "agent.yaml"), agent)
        record_path.write_text(json.dumps(record, indent=2))
        print("SSR_V3_READY", json.dumps(record), flush=True)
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
            print("SSR_V3_COMPLETE", json.dumps(record), flush=True)
        except Exception as error:
            record.update(status="failed", error=repr(error))
            raise
        finally:
            record_path.write_text(json.dumps(record, indent=2))
            env.close()


if __name__ == "__main__":
    main()
