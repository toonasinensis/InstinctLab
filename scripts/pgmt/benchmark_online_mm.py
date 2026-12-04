import argparse
import gymnasium as gym
import json
import math
import statistics
import time
import torch
from pathlib import Path

from isaaclab.app import launch_simulation

import instinctlab.tasks
from instinctlab.tasks.shadowing.pgmt.flat_transition_terrain import CENTER_WIDTH_M
from instinctlab.tasks.shadowing.pgmt.online_mm.buffer import OnlineMotionCfg
from instinctlab.tasks.shadowing.pgmt.online_mm.command import LandingMotion
from instinctlab.tasks.shadowing.pgmt.online_mm.runner import OnlineRunner
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_runner import PGMTSuperMimicRunner
from instinctlab.utils.instinct_rl_cli import load_saved_yaml, resolve_train_cfg
from instinctlab.utils.wrappers.instinct_rl.vecenv_wrapper import InstinctRlVecEnvWrapper


@torch.inference_mode()
def check_windows(runner, sample=None):
    native = runner.env.unwrapped
    mdp = runner.mdp
    if sample is None:
        sample = runner.wm_env.sample_initial_states()
    contexts = runner.wm_env.reference_contexts(sample)
    for step, context in enumerate(contexts[1:]):
        for key in ("window_rotation", "window_velocity", "ref_joints", "ref_clearance"):
            torch.testing.assert_close(context[key], sample["mm_after_" + key][:, step], rtol=0, atol=0)
            if step + 1 < runner.wm_env.horizon:
                torch.testing.assert_close(context[key], sample["mm_before_" + key][:, step + 1], rtol=1e-5, atol=1e-5)
    ctx = mdp.context(dict(mdp.placement(), env_id=runner.ids))
    state = runner.rewards.state()
    predicted, _ = mdp.observations(state, mdp.raw_history(runner.observation), runner.command.terrain.support_z, ctx)
    errors = {}
    for key in ("joint_pos_ref", "joint_vel_ref", "motion_orientation", "motion_height", "corrected_velocity"):
        term = mdp.observation_terms[key]
        real = mdp.process_observation(term.func(native, **term.params), key)
        real = real.reshape(len(runner.ids), -1)
        world = predicted[:, mdp.observation_layout[key]]
        errors[key] = float((real - world).abs().max())
        torch.testing.assert_close(real, world, atol=3e-5, rtol=2e-5)
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("online", "offline"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library")
    parser.add_argument("--package")
    parser.add_argument("--actor-lr", type=float)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--level", type=int, default=4, choices=range(10))
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--behavior-steps", type=int, default=1500)
    args = parser.parse_args()
    if args.num_envs < 2 or args.rounds < 1 or args.behavior_steps < 1:
        parser.error("Use at least two environments, one round and one behavior step")
    task = "Instinct-PGMT-SuperMimic-T3_27-Newton-StairTopStanding-v0"
    cfg, agent = resolve_train_cfg(task, [])
    params = args.checkpoint.parent / "params"
    saved = load_saved_yaml(str(params / "env.yaml"))
    for key, term in saved["rewards"]["lower"].items():
        target = getattr(cfg.rewards.lower, key)
        target.weight = term["weight"]
        target.params["std"] = term["params"]["std"]
    cfg.seed = agent.seed
    cfg.log_dir = str(args.output)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.physics.load_visual_shapes = False
    cfg.terminations.initial_time_out = None
    command = cfg.commands.motion
    command.curriculum_motion_end_min_s = None
    command.enable_terrain_curriculum = False
    command.stair_top_standing_probability = command.standing_bottom_fraction = 0
    command.foothold_adaptation = False
    command.align_lower_std_on_flat_or_standing = True
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {"stairs_lane_clean": generator.sub_terrains["stairs_lane_clean"]}
    lane = generator.sub_terrains["stairs_lane_clean"]
    lane.landing_jitter = 0.0
    lane.width_range = (1.2, 1.2)
    lane_length = CENTER_WIDTH_M + 2 * lane.cycles * ((lane.steps_per_flight - 1) * lane.tread_depth + 1.5)
    generator.size = (lane_length, generator.size[1])
    generator.num_cols = 1
    cfg.scene.terrain.max_init_terrain_level = args.level
    online = args.mode == "online"
    if online:
        if not args.library or not args.package:
            parser.error("--library and --package are required in online mode")
        command.class_type = LandingMotion
        cfg.scene.motion_reference.motion_buffers = {"SOMA": OnlineMotionCfg(path=args.package, library=args.library)}
    else:
        buffer = cfg.scene.motion_reference.motion_buffers["SOMA"]
        buffer.motion_names = ["forward_constant_049", "forward_variable_069"]
        buffer.standing_first_frames = ()
    train = agent.to_dict() | load_saved_yaml(str(params / "agent.yaml"))
    train["initialize_checkpoint"] = str(args.checkpoint)
    t = train["supermimic"]
    if args.actor_lr is not None:
        if not 0 < args.actor_lr or not math.isfinite(args.actor_lr):
            parser.error("--actor-lr must be positive and finite")
        t["actor_optimizer"]["lr"] = args.actor_lr
    t["collection"].update(replay_steps=96, initial_steps=32)
    t["world_model"].update(horizon=4, validation_horizons=(4,), batch_size=16, validation_batch=16, num_batches=1)
    t["policy"].update(batch_size=16, horizon=8, critic_epochs=1, critic_minibatches=1)
    t["execution"].update(compile="none", cuda_graph=False)
    args.output.mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, {"device": "cuda:0", "viz": "none"}):
        env = InstinctRlVecEnvWrapper(gym.make(task, cfg=cfg))
        try:
            runner = (OnlineRunner if online else PGMTSuperMimicRunner)(
                env, train, log_dir=str(args.output), device="cuda:0"
            )
            terrain = env.unwrapped.scene.terrain
            terrain.terrain_levels.fill_(args.level)
            terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
            runner.observation, _ = env.reset()
            runner.warmup_complete = True
            c = runner.command
            runner.collect(32)
            parity = check_windows(runner) if online else None
            times = []
            for i in range(args.rounds + 2):
                started = time.perf_counter()
                metrics = runner.iteration()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                for k, value in metrics.items():
                    if "loss" in k.lower() and not math.isfinite(float(value)):
                        raise RuntimeError(f"Nonfinite {k}")
                if i >= 2:
                    times.append((elapsed, metrics["Performance/collection_seconds"], runner.last_steps))
            result = dict(
                reference_parity_max_abs=parity,
                mode=args.mode,
                actor_lr=t["actor_optimizer"]["lr"],
                level=args.level,
                checkpoint=str(args.checkpoint),
                envs=args.num_envs,
                rounds=len(times),
                gpu=torch.cuda.get_device_name(),
                median_round_s=statistics.median(x[0] for x in times),
                updates_per_s=len(times) / sum(x[0] for x in times),
                collection_env_steps_per_s=args.num_envs * sum(x[2] for x in times) / sum(x[1] for x in times),
            )
            print("BENCHMARK", json.dumps(result), flush=True)
            if online:
                runner.observation, _ = env.reset()
                runner.replay_buffer.clear()
                episode = [0] * args.num_envs
                prev = c.phase.tolist()
                events = []
                checked_phases = set()
                for step in range(args.behavior_steps):
                    runner.step()
                    phase = c.phase.tolist()
                    done = (
                        runner.terminal["done"].tolist()
                        if "done" in runner.terminal
                        else env.unwrapped.reset_buf.tolist()
                    )
                    for i, (old, new) in enumerate(zip(prev, phase)):
                        if done[i]:
                            episode[i] += 1
                        elif new != old:
                            event = dict(
                                step=step,
                                env=i,
                                episode=episode[i],
                                phase=new,
                                hold_s=int(c.hold_steps[i]) * env.unwrapped.step_dt,
                                longest_settled_s=int(c.longest_settled[i]) * env.unwrapped.step_dt,
                                resumed_on_platform=bool(c.resumed_on_platform[i]),
                                mm_speed_mps=float(c.reference.data.base_lin_vel_w.torch[i, 0, :2].norm()),
                                speed_mps=float(c.robot_anchor_lin_vel_w[i, :2].norm()),
                                root_x_m=float(c.robot_anchor_pos_w[i, 0] - c.bounds[i, 0]),
                                feet_x_m=(c.robot_body_pos_w[i, c.foot_ids, 0] - c.bounds[i, 0]).tolist(),
                                platform_m=float(c.bounds[i, 1] - c.bounds[i, 0]),
                            )
                            horizon = runner.wm_env.horizon
                            if new not in checked_phases and int(env.unwrapped.episode_length_buf[i]) >= horizon:
                                ids = runner.ids[i : i + 1]
                                sample = runner.replay_buffer.sequences(
                                    ids, horizon, None, ages=torch.full_like(ids, len(runner.replay_buffer) - horizon)
                                )
                                event["reference_parity_max_abs"] = check_windows(runner, sample)
                                checked_phases.add(new)
                            print("LANDING", json.dumps(event), flush=True)
                            events.append(event)
                    prev = phase
                    if any(e["phase"] == 4 and e["longest_settled_s"] >= 1 for e in events):
                        break
                result.update(
                    events=events,
                    behavior_steps=step + 1,
                    resets=episode,
                    command_cycle=any(e["phase"] == 3 for e in events),
                    completed=any(e["phase"] == 4 and e["longest_settled_s"] >= 1 for e in events),
                )
                if result["command_cycle"]:
                    actor_updates = runner.policy_learner.actor_updates
                    metrics = runner.iteration()
                    if runner.policy_learner.actor_updates <= actor_updates or any(
                        not math.isfinite(float(value)) for key, value in metrics.items() if "loss" in key.lower()
                    ):
                        raise RuntimeError("Training on the landing replay failed")
                    result["updated_from_landing_replay"] = True
            (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            if online and not result["command_cycle"]:
                raise RuntimeError("No episode received both platform stick commands within the pilot")
        finally:
            if online and hasattr(env.unwrapped.command_manager.get_term("motion").motion, "handles"):
                env.unwrapped.command_manager.get_term("motion").motion.handles.close()
            env.close()


if __name__ == "__main__":
    main()
