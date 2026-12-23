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


class TerrainSamplingTests(unittest.TestCase):
    def test_recipe_defaults_and_overrides(self):
        from instinctlab.utils.instinct_rl_cli import resolve_train_cfg

        for overrides, expected in [
            ([], (True, "direction", 0.3)),
            (["agent.sampling_recipe=gpu6"], (True, "direction", 0.3)),
            (["agent.sampling_recipe=jin"], (False, "jin", 0.0)),
            (["agent.sampling_recipe=gpu2"], (True, "jin", 0.0)),
            (
                [
                    "agent.terrain_return_sampling=family",
                    "agent.prioritized_starts=false",
                    "env.commands.motion.off_platform_spawn_probability=0.0",
                ],
                (False, "family", 0.0),
            ),
        ]:
            env, agent = resolve_train_cfg("Instinct-PGMT-SuperMimic-G1-Newton-v0", overrides)
            self.assertEqual(
                (
                    agent.prioritized_starts,
                    agent.terrain_return_sampling,
                    env.commands.motion.off_platform_spawn_probability,
                ),
                expected,
            )

    def test_height187_dr_defaults_and_legacy_recipe(self):
        from instinctlab.utils.instinct_rl_cli import resolve_train_cfg

        task = "Instinct-PGMT-SuperMimic-G1-Newton-v0"
        env, agent = resolve_train_cfg(task, [])
        self.assertEqual(agent.sampling_recipe, "gpu6")
        self.assertEqual(agent.supermimic["policy"]["window_clip_grouping"], "direction")
        self.assertEqual(agent.actor_scan_dr, dict(enabled=True, period_steps=5, offset_m=0.05, noise_m=0.03))
        self.assertEqual(env.events.randomize_actuator_gains.mode, "startup")
        env, agent = resolve_train_cfg(
            task,
            [
                "agent.sampling_recipe=jin",
                "agent.supermimic.policy.window_clip_grouping=family",
                "agent.actor_scan_dr.enabled=false",
                "env.events.randomize_actuator_gains=null",
            ],
        )
        self.assertEqual(agent.supermimic["policy"]["window_clip_grouping"], "family")
        self.assertFalse(agent.prioritized_starts)
        self.assertFalse(agent.actor_scan_dr["enabled"])
        self.assertIsNone(env.events.randomize_actuator_gains)

    def test_reset_and_clip_groupings_are_independent(self):
        from instinctlab.utils.instinct_rl_cli import resolve_train_cfg

        task = "Instinct-PGMT-SuperMimic-G1-Newton-v0"
        _, agent = resolve_train_cfg(task, ["agent.supermimic.policy.window_clip_grouping=family"])
        self.assertEqual(agent.terrain_return_sampling, "direction")
        self.assertEqual(agent.supermimic["policy"]["window_clip_grouping"], "family")
        _, agent = resolve_train_cfg(task, ["agent.terrain_return_sampling=family"])
        self.assertEqual(agent.terrain_return_sampling, "family")
        self.assertEqual(agent.supermimic["policy"]["window_clip_grouping"], "direction")

    def test_grouping_and_checkpoint(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.runners.terrain_sampling import (
            ReturnSamplerCfg,
            TerrainReturnSampler,
        )

        lengths = torch.tensor([112, 83])

        def make(columns):
            return TerrainReturnSampler(lengths, columns, 2, 3, 1.0, ReturnSamplerCfg(horizon=1))

        direction = make(["up", "up", "down"])
        family = make([2, 2, 2])
        ids = torch.arange(3)
        zero = torch.zeros_like(ids)
        frames = direction.encode(ids, zero, zero, zero)
        self.assertEqual(direction._bins(frames).tolist(), [0, 0, 10])
        self.assertEqual(family._bins(family.encode(ids, zero, zero, zero)).tolist(), [0, 0, 0])
        self.assertEqual(direction._bins(direction.encode(ids, zero + 1, zero + 1, zero + 60)).tolist(), [9, 9, 19])
        done = zero.bool()
        direction.record(frames, torch.tensor([0.2, 0.4, 0.8]), ~done, done, done)
        torch.testing.assert_close(direction.value[[0, 10]], torch.tensor([0.3, 0.8]))
        self.assertEqual(direction.ready.tolist(), [True, False, True, False])
        other = make(["up", "up", "down"])
        other.load_state_dict(direction.state_dict())
        torch.testing.assert_close(other.cdf, direction.cdf)
        self.assertTrue((other.cdf.diff() >= 0).all())

    def test_lead_and_short_clips(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.runners.terrain_sampling import (
            ReturnSamplerCfg,
            TerrainReturnSampler,
        )

        lengths = torch.tensor([212, 12])
        cfg = ReturnSamplerCfg(explore=0.0, keep=0.0)
        sampler = TerrainReturnSampler(lengths, ["up"], 1, 1, 1.0, cfg, lead_frames=(50, 50))
        ids = torch.zeros(1024, dtype=torch.long)
        motion, frame = sampler.sample(ids, ids)
        self.assertTrue(((frame >= 0) & (frame + 11 < lengths[motion])).all())
        sampler.value[4] = -10000.0
        sampler.count[4] = 1
        sampler._build_cdf(update=True)
        motion, frame = sampler.sample(ids, ids)
        self.assertTrue(((motion == 0) & (frame == 150)).all())
