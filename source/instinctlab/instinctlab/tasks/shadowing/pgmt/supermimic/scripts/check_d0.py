"""Exercise a single experiment with real Newton data, without updating policy or WM weights."""

import gymnasium as gym
import os
import tempfile
import time
import torch

import warp as wp

from isaaclab.app import launch_simulation
from isaaclab.utils.string import string_to_callable

import instinctlab.tasks  # noqa: F401
from instinctlab.utils import instinct_rl_cli as cli


def memory(tag):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    print(
        tag,
        "MiB used, reserved, other",
        *[int(x / 2**20) for x in (total - free, reserved, total - free - reserved)],
        flush=True
    )


def probe_camera(runner):
    state = runner.rewards.state()[:1024]
    memory("before renderer")
    for i in range(5):
        start = time.perf_counter()
        image = runner.renderer(state)
        torch.cuda.synchronize()
        middle = time.perf_counter()
        runner.visual.encode(image)
        torch.cuda.synchronize()
        print("camera ms", (middle - start) * 1000, "encode ms", (time.perf_counter() - middle) * 1000)
    memory("after renderer")
    print(
        "cuDNN benchmark",
        torch.backends.cudnn.benchmark,
        "Warp live MiB",
        wp.get_mempool_used_mem_current() / 2**20,
        flush=True,
    )


def main():
    args, overrides = cli.parse_cli(cli.build_train_parser(), require_run_name=True)
    env_cfg, cfg = cli.resolve_train_cfg(args.task, overrides)
    cfg = cli.update_instinct_rl_cfg(cfg, args)
    env_cfg.scene.num_envs = args.num_envs or 64
    env_cfg.seed = cfg.seed
    if not args.logroot:
        raise ValueError("Pass an explicit scratch --logroot")
    env_cfg.log_dir = os.path.abspath(args.logroot)
    recipe = cfg.supermimic
    recipe["execution"].update(compile="none", cuda_graph=False)
    if env_cfg.scene.num_envs < 4096:
        recipe["policy"].update(batch_size=64)
        recipe["world_model"].update(batch_size=64, num_batches=1)
        if hasattr(cfg, "depth"):
            cfg.depth.update(batch=64, updates=1)
    cli.pre_launch_video_config(env_cfg, args, video_interval=args.video_interval)
    with launch_simulation(env_cfg, args):
        from instinctlab.utils.wrappers.instinct_rl.vecenv_wrapper import InstinctRlVecEnvWrapper

        env = InstinctRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
        try:
            memory("environment")
            print("cuDNN before runner", torch.backends.cudnn.benchmark, flush=True)
            runner = string_to_callable(cfg.runner_class_name)(
                env, cfg.to_dict(), log_dir=env_cfg.log_dir, device=cfg.device
            )
            runner._before_iteration(False)
            memory("runner")
            if hasattr(runner, "visual"):
                probe_camera(runner)
            for steps in (5, 15, 15):
                runner.collect(steps)
                memory("collected " + str(runner.collection_steps))
            torch.cuda.synchronize()
            start = time.perf_counter()
            runner.collect(10)
            torch.cuda.synchronize()
            print("collection ms per 2.5 steps", (time.perf_counter() - start) * 250, flush=True)
            memory("collection")
            if hasattr(runner, "visual"):
                probe_camera(runner)
            if hasattr(runner, "visual"):
                runner.probes.measure(runner)
                replay = runner.replay_buffer.data
                if runner.depth.mode == "A":
                    same = ~replay["done"][:44]
                    torch.testing.assert_close(replay["next_z"][:44][same], replay["z"][1:45][same])
                    assert (
                        replay["fresh"][:45] == ((replay["episode_step"][:45] + 1) % runner.depth.period == 0)
                    ).all()
            learner = runner.world_model_learner
            learner.update_normalization(runner.replay_buffer, runner.ids, input_ema=True)
            batches = learner.training_batches(runner.replay_buffer, runner.ids, runner.generators["replay"])
            loss, _ = learner.loss(batches[0].to_dict())
            loss.backward()
            assert torch.isfinite(loss)
            if hasattr(runner, "depth") and runner.depth.mode == "A":
                assert runner._dynamics.z_head.weight.grad.norm() > 0
            runner._dynamics.zero_grad(set_to_none=True)
            del batches, loss
            torch.cuda.synchronize()
            start = time.perf_counter()
            runner._dynamics.requires_grad_(False)
            runner.value.requires_grad_(False)
            wm = runner.wm_env
            data = wm.sample_initial_states(initial_frame_only=True)
            inputs = wm.prepare(data, runner.generators["observation"])
            policy = runner.policy_learner
            result = policy._sparse_objective(inputs)
            result["loss"].backward()
            assert result["valid"].all() and torch.isfinite(result["loss"])
            assert all(p.grad is None for p in runner._dynamics.parameters())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in runner.actor.parameters())
            if hasattr(runner, "visual"):
                assert all(p.grad is None for p in runner.visual.online.parameters())
                assert all(p.grad is None for p in runner.visual.target.parameters())
            print("policy backward ms", (time.perf_counter() - start) * 1000)
            print("device free/total MiB", [x / 2**20 for x in torch.cuda.mem_get_info()])
            print("reserved MiB", torch.cuda.max_memory_reserved() / 2**20)
            if hasattr(runner, "visual") and env.num_envs < 4096:
                from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.policy import load_policy
                from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import actor_observation

                with tempfile.TemporaryDirectory(dir=env_cfg.log_dir) as tmp:
                    path = os.path.join(tmp, "check.pt")
                    runner.save(path)
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    loaded, _ = load_policy(saved, env.num_actions, runner.device, "ema")
                    z = runner.held.float()
                    expected = runner.policy_learner.ema(
                        runner.policy.normalizer(actor_observation(runner.observation, z))
                    )
                    torch.testing.assert_close(expected, loaded.act(runner.observation[:, :1678], z))
                    runner.load(path)
                    assert not len(runner.replay_buffer) and not runner.frames.count.any()
                    runner.collect(1)
                    assert (runner.frames.count >= 1).all()
            print(
                "PASS",
                args.task,
                "policy",
                result["loss"].item(),
                "peak MiB",
                torch.cuda.max_memory_allocated() / 2**20,
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
