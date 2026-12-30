"""Height187 real-data EMA, compact critic inputs and frozen playback."""

import torch
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from instinctlab.tasks.shadowing.pgmt.models.restored_cnn import CnnActor
from instinctlab.tasks.shadowing.pgmt.msic.policy import TerrainPolicy
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PolicyInputBatch, PolicyNormalizer, RunningMoments
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_runner import PGMTSuperMimicRunner


class Height187Inputs(unittest.TestCase):
    def test_freeze_counts_only_terrain_and_includes_crossing_batch(self):
        runner = object.__new__(PGMTSuperMimicRunner)
        runner.options = SimpleNamespace(collection=SimpleNamespace(freeze_after=5))
        runner.terrain_input_samples = 0
        runner.command = SimpleNamespace(flat_warmup_active=True)
        runner.policy, runner.input_batch, runner.world_model_learner = Mock(), Mock(), Mock()
        runner.world_model_learner.update_normalization.side_effect = [8, 3, 3, 0]
        runner.replay_buffer, runner.ids, runner.generators = None, None, {"replay": None}
        for flat, count in [(True, 0), (False, 3), (False, 6), (False, 6)]:
            runner.command.flat_warmup_active = flat
            runner._finish_collection()
            self.assertIs(runner._sample_wm_batches(), runner.world_model_learner.training_batches.return_value)
            self.assertEqual(runner.terrain_input_samples, count)
        self.assertEqual(runner.input_batch.finish.call_count, 3)
        calls = runner.world_model_learner.update_normalization.call_args_list
        self.assertEqual([c.kwargs["freeze_inputs"] for c in calls], [False, False, False, True])
        runner.options.collection.freeze_after = 0
        self.assertFalse(runner.inputs_frozen)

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
        player.depth = None  # The isolated fixture bypasses TerrainPolicy.__init__.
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
