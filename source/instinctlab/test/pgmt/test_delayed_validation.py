"""CPU checks of Height187 sampling, frozen validation, future windows and masking."""

import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
from instinctlab.tasks.shadowing.pgmt.supermimic.config import (
    DynamicsCfg,
    ExecutionCfg,
    RepresentationCfg,
    WorldModelLearnerCfg,
    from_dict,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.layouts import RobotLayout
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_delayed_validation import (
    DelayedValidation,
    stratified_ids,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_wm_learner import PGMTWorldModelLearner
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTDynamics
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_replay_buffer import PGMTReplayBuffer
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_representation import REPRESENTATIONS


class TestDelayed(unittest.TestCase):
    def setUp(self):
        self.layout = RobotLayout(29)
        terrain = HeightField(torch.zeros(5, 5), [-2, -2], 1.0)
        rep = REPRESENTATIONS["velocity"](self.layout, RepresentationCfg(), 0.02, 4, torch.zeros(3))
        object.__setattr__(rep, "terrain", terrain)
        model = PGMTDynamics(
            rep,
            terrain,
            DynamicsCfg(hidden_width=16, hidden_layers=1, terrain_widths=(8,)),
            2,
            (0, 1),
            441,
            ExecutionCfg(),
        )
        self.model = model
        cfg = WorldModelLearnerCfg(
            delayed_validation=True, validation_horizons=(2, 4), validation_batch=4, validation_interval=5
        )
        model.predict_delta = lambda *_: self.fail("Called online compiled method")
        old = torch.get_rng_state()
        self.check = DelayedValidation(SimpleNamespace(dynamics=model, context=torch.zeros(4, 2), cfg=cfg), 0)
        torch.testing.assert_close(old, torch.get_rng_state())
        self.replay = PGMTReplayBuffer(6, 2)
        self.state = torch.zeros(4, self.layout.state.width)
        self.state[:, self.layout.state["rotation"].stop - 1] = 1

    def add(self, failure=False, elevation=0.0):
        done = torch.tensor([failure, False, False, False])
        target = self.state.clone()
        target[:, 2] = elevation
        self.replay.insert(
            dict(
                state=self.state,
                next_state=target,
                action=torch.zeros(4, 29),
                previous_action=torch.zeros(4, 29),
                contact=torch.zeros(4, 2),
                next_contact=torch.ones(4, 2),
                family=torch.tensor([0, 0, 2, 2]),
                level=torch.tensor([0, 0, 8, 8]),
                failure=done,
                done=done,
            )
        )

    def test_split(self):
        ids = torch.arange(4096)
        self.assertEqual(len(WorldModelLearnerCfg().training_ids(ids)), 3584)
        self.assertTrue(torch.equal(WorldModelLearnerCfg(wm_holdout=False).training_ids(ids), ids))
        with self.assertRaises(ValueError):
            from_dict(dict(world_model=dict(delayed_validation=True, validation_interval=1)))
        result = stratified_ids(ids // 1024, ids % 10, 1024, 1)
        self.assertEqual(len(result.unique()), 1024)
        self.assertEqual((result // 1024).bincount().tolist(), [256] * 4)

    def test_training_split_matches_normalization_and_replay(self):
        learner = object.__new__(PGMTWorldModelLearner)
        learner.dynamics, learner.context = self.model, torch.zeros(4, 2)
        ids = torch.arange(4)
        for holdout, expected in ((True, [1, 3]), (False, [0, 1, 2, 3])):
            learner.cfg = WorldModelLearnerCfg(wm_holdout=holdout, holdout_stride=2, horizon=1)
            self.add()
            self.assertEqual(learner.update_normalization(self.replay, ids), len(expected))
            batch = learner.sample(self.replay, ids, torch.Generator().manual_seed(42))
            self.assertEqual(batch["env_id"].unique().tolist(), expected)
        self.add()
        self.assertEqual(learner.update_normalization(self.replay, ids, freeze_inputs=True), 0)
        with self.assertRaisesRegex(ValueError, "No held-out"):
            learner.sample(self.replay, ids, torch.Generator(), validation=True)

    def test_frozen_inputs_do_not_short_circuit_unfinished_target_moments(self):
        learner = object.__new__(PGMTWorldModelLearner)
        learner.dynamics, learner.context = self.model, torch.zeros(4, 2)
        learner.cfg = WorldModelLearnerCfg(wm_holdout=False, horizon=1)
        self.model.execution = ExecutionCfg(stream_updates=True)
        self.model.delta_norm.max_count = 4
        self.model.error_norm.max_count = 8
        ids = torch.arange(4)
        for count in (4, 8):
            self.add()
            self.assertEqual(learner.update_normalization(self.replay, ids, freeze_inputs=True), 0)
            self.assertEqual(self.model.delta_norm.count, 4)
            self.assertEqual(self.model.error_norm.count, count)
        self.add()
        with patch.object(self.model.terrain, "local", side_effect=AssertionError("unneeded terrain query")):
            self.assertEqual(learner.update_normalization(self.replay, ids, freeze_inputs=True), 0)
        self.assertEqual(self.replay.added, 0)
        # Restoring an earlier checkpoint must re-enable unfinished moments.
        self.model.delta_norm.count.zero_()
        self.add()
        learner.update_normalization(self.replay, ids, freeze_inputs=True)
        self.assertEqual(self.model.delta_norm.count, 4)

    def test_snapshot_wrap_terminal_and_allreduce(self):
        for _ in range(5):
            self.add(elevation=7.0)
        self.check.step(self.model, self.replay, 5, 5, True)
        self.model.input_norm.mean.fill_(10)
        self.model.delta_head.bias.data.fill_(100)
        self.assertTrue((self.check.predictor.dynamics.input_norm.mean == 0).all())
        self.add()
        self.add(failure=True, elevation=0.3)
        self.assertFalse(self.check.step(self.model, self.replay, 6, 7, True))
        self.add()
        self.add(elevation=0.12)
        self.add(elevation=1.0)
        rng = torch.get_rng_state()
        with patch("torch.distributed.is_initialized", return_value=True), patch(
            "torch.distributed.all_reduce", side_effect=lambda x: x.mul_(2)
        ) as reduce:
            metrics = self.check.step(self.model, self.replay, 7, 10, True)
        reduce.assert_called_once()
        torch.testing.assert_close(rng, torch.get_rng_state())
        self.assertEqual(metrics["snapshot_iteration"], 5)
        self.assertEqual(metrics["h2/valid_count"], 8)
        self.assertEqual(metrics["h4/valid_count"], 6)
        self.assertEqual(metrics["h4/switch_count"], 12)
        self.assertEqual(metrics["failure/h2/count"], 2)
        self.assertEqual(metrics["stairs/L8/h4/valid_count"], 4)
        self.assertAlmostEqual(metrics["h4/heightmap_mae_m"], 0.12, places=5)
        self.assertAlmostEqual(metrics["failure/h2/heightmap_mae_m"], 0.3, places=5)

    def test_stage_change_and_overwrite(self):
        for _ in range(6):
            self.add()
        self.check.step(self.model, self.replay, 5, 6, True)
        self.assertFalse(self.check.step(self.model, self.replay, 7, 10, False))
        self.assertIsNone(self.check.pending)
        self.check.step(self.model, self.replay, 10, 15, False)
        self.assertFalse(self.check.step(self.model, self.replay, 14, 22, False))
        self.assertIsNone(self.check.pending)


if __name__ == "__main__":
    unittest.main()
