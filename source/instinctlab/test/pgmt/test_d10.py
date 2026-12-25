"""D10 owns its CNN inside the actor. No simulator assets are required."""

import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from instinctlab.tasks.shadowing.pgmt.config.g1 import pgmt_supermimic_cfg as recipes
from instinctlab.tasks.shadowing.pgmt.supermimic.envs.d0_env import D0Env, PGMTWorldModelEnv
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import (
    D0Config,
    D10Actor,
    PolicyVision,
    actor_observation,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0_inference import D0Inference
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.d0_runner import D0Runner


def render(pose):
    assert not pose.requires_grad
    return pose[:, :1, None].expand(-1, 32, 48).to(torch.int16)


class PolicyVisionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.actor = D10Actor()
        self.cfg = D0Config("D10", chunk=3)
        self.visual = PolicyVision(self.actor, self.cfg, "cpu")

    def test_gradient_boundary_and_five_uses(self):
        depth = torch.full((3, 32, 48), 1500.0, requires_grad=True)
        physical = torch.randn(3, 1865, requires_grad=True)
        z = self.visual.encode(depth)
        action = self.actor(actor_observation(physical, z, policy_gradient=True))
        params = list(self.actor.encoder.parameters())
        gradient = torch.autograd.grad(action.sum(), params, retain_graph=True)
        sum(self.actor(actor_observation(physical, z, policy_gradient=True)).sum() for _ in range(5)).backward()
        self.assertIsNone(depth.grad)
        self.assertGreater(physical.grad[:, :1678].norm(), 0)
        self.assertEqual(physical.grad[:, 1678:].norm(), 0)
        self.assertGreater(gradient[0].norm(), 0)
        for p, g in zip(params, gradient, strict=True):
            torch.testing.assert_close(p.grad, 5 * g)

    def test_exposure_snapshot_and_episode_reset(self):
        runner = object.__new__(D0Runner)
        runner.depth, runner.visual, runner.renderer = self.cfg, self.visual, render
        runner.ids = torch.arange(2)
        runner.observation = torch.zeros(2, 1865)
        runner.held = torch.zeros(2, 64).half()
        runner.camera_pose = torch.zeros(2, 42)
        runner.valid = torch.zeros(2, dtype=torch.bool)
        runner.exposed = torch.zeros_like(runner.valid)
        runner.z_sums = torch.zeros(129)
        record = dict(episode_step=torch.tensor([4, 2]))
        runner.collection_actor_input(torch.full((2, 71), 500.0), record)
        runner._refresh(torch.full((2, 71), 1000.0), runner.ids[runner.due])
        self.assertEqual(record["camera_pose"][:, 0].tolist(), [500, 500])
        self.assertEqual(runner.camera_pose[:, 0].tolist(), [1000, 500])
        new = dict(episode_step=torch.tensor([5, 0]))
        runner.collection_actor_input(torch.full((2, 71), 1200.0), new)
        self.assertEqual(new["camera_pose"][:, 0].tolist(), [1000, 1200])

    def test_sparse_replay_matches_main_gradient(self):
        wm = object.__new__(D0Env)
        wm.visual, wm.renderer, wm.horizon = self.visual, render, 8
        phase = torch.tensor([4, 1, 2, 4, 0, 0, 4])
        wm.ids = torch.arange(len(phase))
        wm.data = dict(episode_step=phase[:, None], camera_pose=torch.full((7, 1, 42), 400.0))
        ids, valid = wm.camera_groups(phase)
        with patch.object(PGMTWorldModelEnv, "_on_reset"):
            wm._on_reset(dict(camera_ids=ids, camera_valid=valid))
        expected = torch.full((7,), 400)
        for i in range(1, wm.horizon + 1):
            state = torch.full((7, 71), 400.0 + 100 * i, requires_grad=True)
            z = wm.external_latent(state, i)
            wm.visual_path.append(z)
            if i < wm.horizon:
                expected[(phase + i) % 5 == 0] = 400 + 100 * i
            want = self.visual.encode(render(expected[:, None]))
            torch.testing.assert_close(z, want)
        rows = torch.tensor([0, 2, 5])
        params = list(self.actor.encoder.parameters())
        main = torch.stack(wm.visual_path[:-1])[:, rows]
        grad = torch.autograd.grad(main.square().sum(), params)
        obs = torch.zeros(len(rows), 1865)
        replay = torch.stack([wm.survival_observation(obs, rows, i)[1][:, 1678:1742] for i in range(wm.horizon)])
        torch.testing.assert_close(replay, main, rtol=0, atol=0)
        self.assertGreater(grad[0].norm(), 0)
        for g, h in zip(grad, torch.autograd.grad(replay.square().sum(), params), strict=True):
            torch.testing.assert_close(g, h, rtol=5e-5, atol=2e-5)
        wm.release_rollout()
        self.assertIsNone(wm.frames)

    def test_deployment_uses_selected_actor_encoder(self):
        cfg = recipes.D0D10Cfg().to_dict()
        self.assertEqual(cfg["supermimic"], recipes.D0C10Cfg().to_dict()["supermimic"])
        contract = dict(depth_schema="d0-policy-cnn-v1", depth=cfg["depth"])
        policy = SimpleNamespace(network=self.actor)
        saved = dict(supermimic=dict(contract=contract), depth={})
        live = D0Inference.from_checkpoint(policy, saved, "cpu")
        self.assertIs(live.encoder, self.actor.encoder)
        image = torch.randint(0, 2500, (3, 32, 48))
        torch.testing.assert_close(live.encode(image), self.visual.encode(image).half().float())
