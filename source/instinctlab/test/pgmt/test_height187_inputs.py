"""Height187 real-data EMA, compact critic inputs and frozen playback."""

import torch
import unittest

from instinctlab.tasks.shadowing.pgmt.models.restored_cnn import CnnActor
from instinctlab.tasks.shadowing.pgmt.msic.policy import TerrainPolicy
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PolicyInputBatch, PolicyNormalizer, RunningMoments


class Height187Inputs(unittest.TestCase):
    def test_shared_action_scale_and_frozen_playback(self):
        norm = PolicyNormalizer(1865, scan_width=187).eval()
        batch = PolicyInputBatch(norm, 930, 10, 29)
        obs = torch.randn(8, 1865)
        actions = torch.randn(8, 29)
        actions[:, 0] = 0.25
        for x, a in zip(obs.chunk(2), actions.chunk(2)):
            batch.observe(x, a)
        self.assertEqual(norm.count.item(), 0)
        batch.finish()
        x = norm(obs)
        expected = (obs[:, 640:930].view(8, 10, 29) - actions.mean(0)) / actions.std(0, unbiased=False).clamp_min(0.05)
        torch.testing.assert_close(x[:, 640:930].view_as(expected), expected)
        torch.testing.assert_close(x[:, 901:930], expected[:, -1])
        torch.testing.assert_close(x[:, 1678:], obs[:, 1678:])
        player = TerrainPolicy.__new__(TerrainPolicy)
        player.mean, player.std, player.actor = norm._mean, norm._std, CnnActor().eval()
        terms = dict(zip(("prop", "rbt_cmd_mf", "terrain"), obs.split((930, 748, 187), -1)))
        torch.testing.assert_close(player._forward(terms)["actions"], player.actor(x))
        self.assertEqual(norm.count.item(), 8)
        batch.observe(obs + 2, actions + 1)
        batch.finish()
        torch.testing.assert_close(norm._mean[0, :640], obs[:, :640].mean(0) + 0.02)
        torch.testing.assert_close(norm._mean[0, 930:1678], obs[:, 930:1678].mean(0) + 0.02)
        torch.testing.assert_close(norm._var[0, 901:930], actions.var(0, unbiased=False) + 0.0099)

    def test_world_model_only_inputs_continue_past_count_limit(self):
        inputs, targets = (RunningMoments(2, max_count=2) for _ in range(2))
        x = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
        for batch in (x, x + 5):
            inputs.update(batch, ema=True)
            targets.update(batch)
        torch.testing.assert_close(inputs.mean, x.mean(0) + 0.05)
        torch.testing.assert_close(inputs.variance, torch.full((2,), 1.2475))
        torch.testing.assert_close(targets.mean, x.mean(0))
