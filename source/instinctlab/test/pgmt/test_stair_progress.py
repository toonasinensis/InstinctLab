import torch
from types import SimpleNamespace

import pytest

from instinctlab.tasks.shadowing.pgmt.episode_rewards import EpisodeRewards
from instinctlab.tasks.shadowing.pgmt.supermimic.config import SuperMimicCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_checkpoint import contract
from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_progress import StairProgressReward


@pytest.mark.parametrize("all_terrains", [False, True])
def test_stair_progress_gates_positive_rewards_and_provides_gradient_at_zero(all_terrains):
    progress = StairProgressReward(0.02, 0.32, 0.2, 0.05, 0.5, 0.5, all_terrains=all_terrains)
    history = torch.zeros(7, progress.steps, 4)
    future = torch.tensor(
        [
            [0.0, 0, 0.16, 0],
            [0.08, 0, 0.16, 0],
            [-0.08, 0, 0.16, 0],
            [0, 0.08, 0.16, 0],
            [0, 0, 0.01, 0],
            [0, 0, 0.16, 0],
            [0.048, 0, 0.16, 0],
        ],
        requires_grad=True,
    )
    family = torch.tensor([2, 2, 2, 2, 2, 0, 2])[:, None]
    rewards = torch.tensor([2.0, -1.0]).expand(7, 1, -1)
    actual = progress.apply(rewards, history, future[:, None], family)[:, 0]
    expected = torch.tensor(
        [
            [0, -1, 0],
            [2, -1, 0.005],
            [0, -1, -0.005],
            [0, -1, 0],
            [2, -1, 0],
            [0 if all_terrains else 2, -1, 0],
            [1, -1, 0.003],
        ]
    )
    torch.testing.assert_close(actual, expected)
    actual[0].sum().backward()
    assert future.grad[0, 0] > 0
    torch.testing.assert_close(future.grad[0, 1], torch.zeros(()))


def test_stair_progress_rollout_matches_native_history_and_resets():
    progress = StairProgressReward(0.02, 0.32, 0.2, 0.05, 0.5, 0.5)
    step = torch.arange(1, 36) * 0.02
    future = torch.stack((step * 0.18, step * 0, step * 0.5, step * 0), dim=-1)[None]
    position = torch.zeros(1, 4)
    reset = torch.tensor([True])
    history = progress.record(None, position, reset)
    rewards = torch.ones(1, 35, 2)
    family = torch.full((1, 35), 2)
    imagined = progress.apply(rewards, history, future, family)
    native = []
    for i in range(future.shape[1]):
        point = future[:, i : i + 1]
        native.append(progress.apply(rewards[:, i : i + 1], history, point, family[:, i : i + 1]))
        history = progress.record(history, point[:, 0], ~reset)
    torch.testing.assert_close(torch.cat(native, dim=1), imagined)
    new = progress.record(history, position + 20, reset)
    torch.testing.assert_close(new, torch.full_like(history, 20))


@pytest.mark.parametrize("analytic", [(), ("footstep/illegal", "footstep/acceleration")])
def test_episode_progress_is_counted_once_and_separate_from_analytic_rewards(analytic):
    terms = ("base", "match", "support", "penetration", "slip", *analytic, "progress/all_terrains")
    episodes = EpisodeRewards(1, terms, 1, 10, "cpu")
    rewards = torch.arange(1, len(terms) + 1)[None].float()
    episodes.add(rewards, torch.tensor([True]))
    metrics = episodes.take()
    assert metrics["Episode_Reward/progress_all_terrains"] == pytest.approx(len(terms) / 10)
    assert metrics["Episode_Reward/total"] == pytest.approx(float(rewards.sum()) / 10)
    if analytic:
        assert metrics["Episode_Reward/analytic2"] == pytest.approx(1.3)
    else:
        assert "Episode_Reward/analytic2" not in metrics


def test_checkpoint_distinguishes_all_terrain_and_preserves_historical_stairs_contract():
    runner = SimpleNamespace(
        options=SuperMimicCfg(),
        env=SimpleNamespace(num_envs=8),
        command=SimpleNamespace(sampling_contract={}),
        rewards=SimpleNamespace(contract={}),
        checkpoint_extra_contract=lambda: {"ssr": {"weight": 2.0}},
        train_cfg=dict(policy={}, foot_contact={}, analytic_foot={}, flat_warmup_updates=2000, termination_softness={}),
    )
    original = contract(runner)
    params = dict(window_s=0.32, walk_speed=0.20, deadband_speed=0.05, full_fraction=0.5, weight=0.5)
    runner.train_cfg["progress_reward"] = dict(params, enabled=False, all_terrains=False)
    assert contract(runner) == original
    runner.train_cfg["progress_reward"]["enabled"] = True
    assert contract(runner) == original | {"progress_reward": dict(params, enabled=True)}
    runner.train_cfg["progress_reward"]["all_terrains"] = True
    assert contract(runner) == original | {"progress_reward": dict(params, enabled=True, all_terrains=True)}
