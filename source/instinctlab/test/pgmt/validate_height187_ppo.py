"""Compare the PPO and BPTT inputs and logged real rewards on one Newton trajectory."""

import copy
import gymnasium as gym
import json
import torch

from isaaclab.app import launch_simulation

import instinctlab.tasks  # noqa: F401
from instinctlab.tasks.shadowing.pgmt.height187_ppo import Height187PPORunner
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_runner import PGMTSuperMimicRunner
from instinctlab.utils import instinct_rl_cli as cli


@torch.no_grad()
def compare(ppo, base):
    ppo.observation, _ = ppo.env.get_observations()
    ppo.normalizer.update(ppo.observation)
    ppo.batch_normalizer.load_state_dict(ppo.normalizer.state_dict())
    base.policy.normalizer.load_state_dict(ppo.normalizer.state_dict())
    absolute = dict(actor_input=0.0, actor_output=0.0, critic_input=0.0, rewards=0.0)
    term_delta = None
    timeouts = failures = 0
    reward_seen = None

    def check(key, actual, expected):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        absolute[key] = max(absolute[key], float((actual - expected).abs().max()))

    for step in range(32):
        if step == 8:
            ppo.collection_steps = ppo.flat_steps
            ppo._begin_rollout()
            ppo.native.termination_manager.get_term_cfg("initial_time_out").func.limits[0] = 1
        for runner in (ppo, base):
            runner.foot_rewards.set_updates(0 if step < 8 else 1000)
        actor_obs, critic_obs, _ = ppo._inputs()
        check("actor_input", actor_obs, base.policy.normalizer(ppo.observation))
        context = base.rewards.context()
        placement = base.mdp.placement()
        context["phase"] = base.mdp.context(placement | {"env_id": base.ids})["phase"]
        check(
            "critic_input",
            critic_obs,
            base.mdp.value_features(
                base.rewards.state(),
                ppo.observation,
                base.command.terrain.support_z,
                context,
                base.context,
            ),
        )
        action = ppo.actor_critic.act_inference(actor_obs)
        check("actor_output", action, base.policy.collect(ppo.observation))
        ppo.observation, _, done, info = ppo.env.step(action)
        expected = torch.cat(
            [base.terminal[key] for key in ("native_reward", "native_foot_reward", "native_analytic_reward")], -1
        )
        check("rewards", ppo.reward_terms, expected)
        delta = (ppo.reward_terms - expected).abs().amax(0)
        term_delta = delta if term_delta is None else term_delta.maximum(delta)
        seen = expected.abs().amax(0)
        reward_seen = seen if reward_seen is None else reward_seen.maximum(seen)
        timeouts += ppo.timeout_ids.numel()
        failures += int(done.sum() - info["bootstrap_time_outs"].sum())
        assert info["bootstrap_time_outs"].sum() == ppo.timeout_ids.numel()
        if ppo.timeout_ids.numel():
            assert ppo.timeout_values.shape == (ppo.timeout_ids.numel(), 1)
            assert torch.isfinite(ppo.timeout_values).all()

    assert not ppo.command.flat_warmup_active and timeouts > 0
    assert reward_seen[len(base.rewards.terms) :].any()
    print(
        "HEIGHT187_PPO_PARITY",
        json.dumps(
            {
                "steps_per_env": 32,
                "envs": ppo.env.num_envs,
                "max_abs": absolute,
                "max_abs_by_term": dict(zip(ppo.logger.terms, term_delta.tolist(), strict=True)),
                "timeouts": timeouts,
                "failures": failures,
            }
        ),
        flush=True,
    )


def main():
    args, overrides = cli.parse_cli(cli.build_train_parser(), require_run_name=True)
    env_cfg, agent = cli.resolve_train_cfg(args.task, overrides)
    agent = cli.update_instinct_rl_cfg(agent, args)
    env_cfg.scene.num_envs, env_cfg.seed = args.num_envs, agent.seed
    env_cfg.log_dir = args.logroot
    with launch_simulation(env_cfg, args):
        from instinctlab.utils.wrappers.instinct_rl.vecenv_wrapper import InstinctRlVecEnvWrapper

        env = InstinctRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
        cfg = agent.to_dict()
        base_cfg = copy.deepcopy(cfg)
        base_cfg["supermimic"]["execution"].update(compile="none", cuda_graph=False)
        base_cfg["supermimic"]["dynamics"]["hidden_width"] = 128
        ppo = Height187PPORunner(env, cfg, args.logroot, agent.device)
        base = PGMTSuperMimicRunner(env, base_cfg, args.logroot, agent.device)
        try:
            compare(ppo, base)
        finally:
            base._cleanup()
            env.close()


if __name__ == "__main__":
    main()
