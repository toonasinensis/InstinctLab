"""Numerical checks for Height187 D: offline geometry, gradients and Base isolation."""

import torch
import unittest
from dataclasses import replace

from instinctlab.assets.pgmt_g1 import G1_CYLINDER_CFG, JOINT_NAMES
from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
from instinctlab.tasks.shadowing.pgmt.supermimic.config import DynamicsCfg, ExecutionCfg, RepresentationCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.foot_patch import FootPatch
from instinctlab.tasks.shadowing.pgmt.supermimic.layouts import RobotLayout
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_delayed_validation import frozen_model
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTDynamics
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_representation import REPRESENTATIONS
from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_rewards import RobotKinematics


class TestFootPatch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.legs = RobotKinematics(
            G1_CYLINDER_CFG.spawn.asset_path, JOINT_NAMES, ["left_ankle_roll_link", "right_ankle_roll_link"], "cpu"
        )
        heights = torch.zeros(401, 401)
        heights[:, 201:] = 0.15
        self.field = HeightField(heights, (-2.0, -2.0), 0.01)
        self.patch = FootPatch(self.legs, self.field)
        self.states = torch.randn(128, 71) * 0.24
        self.states[:, 2] += 0.78
        self.states[:, 3:7] = torch.nn.functional.normalize(self.states[:, 3:7], dim=-1)
        self.states[0].zero_()
        self.states[0, 6] = 1

    def test_pose_values_and_gradients_match_urdf(self):
        state = self.states.requires_grad_()
        position, rotation, _, _ = self.legs.forward(state, None, None, velocities=False)
        pos, rot = self.patch.poses(state)
        torch.testing.assert_close(pos, position, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(rot, rotation, rtol=1e-5, atol=1e-6)
        points = position[:, :, None] + torch.einsum("bfij,pj->bfpi", rotation, self.patch.grid)
        ground, valid = self.field.query(points[..., :2].detach())
        self.assertTrue(valid.all())
        self.assertTrue((ground[0] == 0).any() and (ground[0] > 0).any())
        expected = (points[..., 2] - ground).flatten(1)
        actual = self.patch(state)
        self.assertEqual(actual.shape, (128, 70))
        self.assertTrue((actual < 0).any())
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        weights = torch.randn_like(expected)
        da = torch.autograd.grad(actual, state, weights)[0]
        de = torch.autograd.grad(expected, state, weights)[0]
        torch.testing.assert_close(da, de, rtol=3e-5, atol=5e-5)
        self.assertEqual(da[:, :2].count_nonzero(), 0)
        torch.testing.assert_close(da[:, 2], weights.sum(1), rtol=1e-5, atol=1e-5)
        self.assertGreater(da[:, 13:42].abs().sum(), 0)

    def test_shared_init_normalization_and_checkpoints(self):
        rep = REPRESENTATIONS["velocity"](RobotLayout(29), RepresentationCfg(), 0.02, 4, torch.zeros(3))
        base = DynamicsCfg(hidden_width=16, hidden_layers=1, terrain_widths=(8,))
        self.assertFalse(base.foot_patch)

        def make(cfg):
            torch.manual_seed(42)
            return PGMTDynamics(rep, self.field, cfg, 2, (0, 1), 187, ExecutionCfg())

        a = make(base)
        d = make(replace(base, foot_patch=True))
        rng = torch.get_rng_state()
        d.enable_foot_patch(self.patch, 42)
        torch.testing.assert_close(rng, torch.get_rng_state())
        for key, value in a.named_parameters():
            other = d.get_parameter(key)
            if key == "trunk.0.weight":
                self.assertEqual(other.shape[1], value.shape[1] + 70)
                other = other[:, :-70]
            torch.testing.assert_close(value, other, rtol=0, atol=0)
        state = self.states[:8]
        u, scan, xi = torch.randn(8, 29), torch.randn(8, 187), torch.randn(8, 2)
        args = state, u, u, scan, xi
        inputs = a.inputs(*args)
        extended = d.inputs(*args)
        torch.testing.assert_close(extended[:, -2:], xi)
        torch.testing.assert_close(extended[:, :-72], inputs[:, :-2])
        torch.testing.assert_close(extended[:, -72:-2], self.patch(state))
        d.input_norm.update(extended)
        a.input_norm.update(inputs)
        for name in ("mean", "variance"):
            before, after = getattr(a.input_norm, name), getattr(d.input_norm, name)
            torch.testing.assert_close(after[-2:], before[-2:])
            torch.testing.assert_close(after[:-72], before[:-2])
        # Validation shares the fixed raster, but never live weights or normalization buffers.
        snapshot = frozen_model(d)
        self.assertIs(snapshot.foot_patch, self.patch)
        self.assertNotEqual(snapshot.trunk[0].weight.data_ptr(), d.trunk[0].weight.data_ptr())
        self.assertNotEqual(snapshot.input_norm.mean.data_ptr(), d.input_norm.mean.data_ptr())
        torch.testing.assert_close(snapshot.predict_transition(*args), d.predict_transition(*args))
        # No raster or kinematics in checkpoint. The extended model loads strictly.
        saved = d.state_dict()
        self.assertEqual(saved.keys(), a.state_dict().keys())
        restored = make(d.cfg)
        restored.enable_foot_patch(self.patch, 43)
        restored.load_state_dict(saved)
        torch.testing.assert_close(restored.predict_transition(*args), d.predict_transition(*args))
        self.assertFalse(torch.equal(a.predict_transition(*args)[1], d.predict_transition(*args)[1]))
        with torch.no_grad():
            d.trunk[0].weight[:, -70:].zero_()
        torch.testing.assert_close(a.predict_transition(*args), d.predict_transition(*args), rtol=1e-5, atol=1e-6)

    def test_reject_coarse_raster(self):
        with self.assertRaises(ValueError):
            FootPatch(self.legs, HeightField(torch.zeros(11, 11), (0, 0), 0.05))
