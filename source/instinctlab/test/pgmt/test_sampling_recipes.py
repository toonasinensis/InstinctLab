"""Sampling recipe regressions for Height187."""

import torch
import unittest

from instinctlab.tasks.shadowing.pgmt.supermimic.priority_starts import prioritize, update_bins


class PriorityTests(unittest.TestCase):
    def test_uniform_gradient_and_biased_selection(self):
        values = torch.arange(8192).float()
        ema = torch.zeros(32)
        selected, groups, weights = prioritize(values, ema, 2048, torch.Generator().manual_seed(42))
        self.assertEqual(selected.unique().numel(), 2048)
        self.assertGreater(int((groups < 8).sum()), int((groups >= 24).sum()))
        torch.testing.assert_close(weights.mean(), torch.tensor(1.0))
        self.assertTrue((weights > 0).all())
        expected = (1.375 - 0.75 * groups / 31).rsqrt()
        torch.testing.assert_close(weights, expected / expected.mean())

    def test_gradient_statistics(self):
        ema = torch.zeros(3)
        values = torch.tensor([1.0, 3.0, float("nan"), 5.0])
        ids = torch.tensor([0, 0, 1, 2])
        update_bins(ema, ids, values, values.isfinite())
        torch.testing.assert_close(ema, torch.tensor([2.0, 0.0, 5.0]))
        update_bins(ema, ids, values + 2.0, values.isfinite())
        torch.testing.assert_close(ema, torch.tensor([2.1, 0.0, 5.1]))
