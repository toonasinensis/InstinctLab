"""Single-frame LN contracts for the predictor, raycast, policy and joint variants."""

import copy
import gymnasium as gym
import torch
import unittest
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.foot_search import _select
from instinctlab.tasks.shadowing.pgmt.supermimic.config import OptimizerCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.envs.d0_env import D0Env
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_policy_learner import PGMTActorCriticPolicyLearner
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import (
    D0Config,
    DepthInput,
    JointLNActor,
    JointReconstruction,
    LNActor,
    PolicyLNActor,
    Representation,
    VisualLearner,
    actor_observation,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0_inference import D0Inference


class SingleFrameLNTests(unittest.TestCase):
    def test_same_clock_and_initial_weights(self):
        for variant in ("B10", "C10", "B10LN", "C10LN", "D10LN", "J10LN"):
            gym.spec(f"Instinct-PGMT-SuperMimicD0{variant}-G1-Newton-v0")
            self.assertEqual(D0Config(variant).period, 5)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            head = LNActor().state_dict()
            torch.random.default_generator.manual_seed(42 + 71527)
            encoder = Representation(ln=True).encoder.state_dict()
            for actor_type in (PolicyLNActor, JointLNActor):
                torch.random.default_generator.manual_seed(42)
                actor = actor_type()
                for name, value in head.items():
                    torch.testing.assert_close(actor.state_dict()[name], value, rtol=0, atol=0)
                torch.testing.assert_close(actor.encoder.state_dict(), encoder, rtol=0, atol=0)

    def test_independent_encoder_deployment_and_predictor(self):
        images = torch.randint(0, 2500, (4, 36, 64), dtype=torch.int16)
        for variant in ("B10LN", "C10LN"):
            cfg = D0Config(variant)
            visual = VisualLearner(cfg, "cpu")
            saved = dict(
                supermimic=dict(contract=dict(depth_schema="d0-e0-ln-v1", depth=dict(variant=variant))),
                depth=dict(target=visual.target.state_dict()),
            )
            policy = SimpleNamespace(network=LNActor())
            live = D0Inference.from_checkpoint(policy, saved, "cpu")
            latent = visual.encode(images[:, 2:-2, 8:-8])
            self.assertFalse(latent.requires_grad)
            torch.testing.assert_close(latent.mean(-1), torch.zeros(4), atol=1e-5, rtol=0)
            torch.testing.assert_close(live.encode(images), latent.half().float())
            if variant == "B10LN":
                predicted = visual.predictor(torch.randn(4, 219))
                torch.testing.assert_close(predicted.mean(-1), torch.zeros(4), atol=1e-5, rtol=0)

    def test_c_raycast_does_not_pass_state_gradients_to_warp(self):
        env = object.__new__(D0Env)
        env.horizon = 32
        env.visual = SimpleNamespace(cfg=D0Config("C10LN"), encode=lambda depth: depth.expand(-1, 64))
        env.visual_path = [torch.zeros(3, 64)]
        env.groups = ({1: torch.tensor([0, 2])}, {1: torch.tensor([True, False])})

        def render(pose):
            self.assertFalse(pose.requires_grad)
            return pose[:, :1]

        env.renderer = render
        state = torch.ones(3, 71, requires_grad=True)
        out = env.external_latent(state, 1)
        torch.testing.assert_close(out[:, 0], torch.tensor([1.0, 0.0, 0.0]))
        self.assertFalse(out.requires_grad)
        self.assertTrue(state.requires_grad)

    def test_joint_gradient_matches_single_objective(self):
        actor = JointLNActor()
        learner = object.__new__(PGMTActorCriticPolicyLearner)
        learner.value = None
        learner.actor_cfg = OptimizerCfg(kind="muon", clip_grad_value=0.1)
        learner.actor_optimizer, learner.encoder_optimizer = learner._build_optimizers(actor)
        learner.policy = SimpleNamespace(network=actor)
        self.assertFalse(set(learner.head_params) & set(learner.encoder_params))
        self.assertEqual(set(learner.head_params) | set(learner.encoder_params), set(actor.parameters()))
        learner.ema = copy.deepcopy(actor)
        learner.cfg = SimpleNamespace(ema_decay=0.995)
        learner.actor_updates = 1
        aux = JointReconstruction(D0Config("J10LN", updates=2, batch=6, bf16=False), "cpu")
        image = torch.randint(0, 2500, (6, 32, 48), dtype=torch.int16)
        target = torch.randn(6, 187)
        mask = torch.rand_like(target) > 0.25
        replay = SimpleNamespace(sample=lambda rows, generator: (image, target, mask, None))
        z = actor.encoder(DepthInput()(image))
        mse = ((aux.net.decoder(z) - target).square() * mask).sum() / mask.sum()
        loss = actor(actor_observation(torch.randn(6, 1678), z, policy_gradient=True)).square().mean()
        ref = torch.autograd.grad(loss + mse, learner.encoder_params, retain_graph=True)
        expected = torch.cat([g.flatten() for g in ref])
        expected *= (1.0 / (expected.norm() + 1e-6)).clamp_max(1.0)
        metrics = aux.prepare(learner, replay, torch.arange(6), torch.Generator())
        head_norm, policy_norm = learner._split_step(loss)
        self.assertGreater(min(head_norm, policy_norm, metrics["Depth/aux_gradient_norm"]), 0)
        actual = torch.cat([p.grad.flatten() for p in learner.encoder_params])
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        before = next(learner.ema.encoder.parameters()).detach().clone()
        learner.update_ema()
        torch.testing.assert_close(
            next(learner.ema.encoder.parameters()), before.lerp(next(actor.encoder.parameters()), 0.9)
        )

    @unittest.skipUnless(torch.cuda.is_available(), "Triton requires CUDA")
    def test_sole_search_nonfinite_and_last_valid_vertex(self):
        with torch.device("cuda"):
            n = 238
            rotations = torch.eye(3).repeat(6, 1, 1)
            positions = torch.zeros(6, 3)
            vertices = torch.ones(2, n, 3)
            vertices[:, -1, 2] = -1
            heights = torch.zeros(6, n)
            heights[0] = torch.nan
            heights[1, 207] = torch.nan
            heights[2, -1] = torch.inf
            heights[3, 0] = -torch.inf
            offsets = torch.empty(6, 3)
            indices = torch.empty(6, dtype=torch.int64)
            _select[(6,)](rotations, positions, vertices, heights, offsets, indices, 2, n, 256, num_warps=2)
            self.assertEqual(indices.tolist(), [-1, -1, -1, -1, 237, 237])
            self.assertTrue(torch.isfinite(offsets).all())
