"""Bootstrap supervision and ensemble inference on CPU, without Newton."""

import torch
import unittest
from dataclasses import asdict
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.supermimic.config import (
    DynamicsCfg,
    ExecutionCfg,
    PolicyLearnerCfg,
    RepresentationCfg,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.layouts import RobotLayout
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_wm_learner import PGMTWorldModelLearner
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTDynamics
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_representation import VelocityRepresentation
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_checkpoint import _restore_option_defaults


class EnsembleTests(unittest.TestCase):
    def test_resume_upgrades_only_present_legacy_sections(self):
        partial = {"execution": {"bf16": False}}
        _restore_option_defaults(partial)
        self.assertEqual(partial, {"execution": {"bf16": False}})

        policy = asdict(PolicyLearnerCfg())
        dynamics = asdict(DynamicsCfg())
        legacy = {
            "dynamics": {k: v for k, v in dynamics.items() if k != "ensemble_size"},
            "policy": {k: v for k, v in policy.items() if not k.startswith("uncertainty_")},
        }
        _restore_option_defaults(legacy)
        self.assertEqual(legacy, {"dynamics": dynamics, "policy": policy})
        self.assertEqual(legacy["dynamics"]["ensemble_size"], 1)

    def test_resume_preserves_explicit_ensemble_and_penalty(self):
        policy = PolicyLearnerCfg(uncertainty_penalty=0.01)
        options = {"dynamics": {"ensemble_size": 5}, "policy": asdict(policy)}
        _restore_option_defaults(options)
        self.assertEqual(options, {"dynamics": {"ensemble_size": 5}, "policy": asdict(policy)})

    def test_bootstrap_and_holdout(self):
        learner = PGMTWorldModelLearner.__new__(PGMTWorldModelLearner)
        learner.cfg = SimpleNamespace(batch_size=32, validation_batch=16, horizon=8, holdout_stride=8)
        learner.dynamics = SimpleNamespace(cfg=DynamicsCfg(ensemble_size=5))
        replay = SimpleNamespace(sequences=lambda ids, *args, **kwargs: {"env_id": ids})
        generator = torch.Generator().manual_seed(10)
        train = learner.sample(replay, torch.arange(64), generator)
        holdout = learner.sample(replay, torch.arange(64), generator, validation=True)
        self.assertTrue((train["env_id"] % 8 != 0).all())
        self.assertTrue((holdout["env_id"] % 8 == 0).all())
        self.assertNotIn("bootstrap", holdout)
        weights = train["bootstrap"]
        self.assertTrue((weights.sum(0) == 32).all())
        self.assertFalse(torch.equal(weights[:, 0], weights[:, 1]))

    def test_member_gradients_and_inference(self):
        torch.manual_seed(12)
        layout = RobotLayout(29)
        rep = VelocityRepresentation(layout, RepresentationCfg(), 0.02, 4, torch.zeros(3))
        cfg = DynamicsCfg(ensemble_size=5, hidden_width=16, hidden_layers=1, terrain_widths=(8,))
        terrain = SimpleNamespace(query=lambda xy: (xy[:, 0] * 0, None))
        model = PGMTDynamics(rep, terrain, cfg, 2, (0, 1), 5, ExecutionCfg())
        learner = PGMTWorldModelLearner.__new__(PGMTWorldModelLearner)
        learner.dynamics = model
        learner.context = torch.zeros(8, 2)
        learner.contact_ids = torch.arange(2)
        state = torch.zeros(8, layout.state.width)
        state[:, layout.state["rotation"]] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        heights, action = torch.zeros(8, 5), torch.randn(8, 29)
        data = dict(
            action=action[:, None],
            previous_action=action[:, None],
            env_id=torch.arange(8),
            next_state=state[:, None] + 0.001,
            next_contact=torch.ones(8, 1, 2),
            bootstrap=torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]]).expand(8, -1),
        )
        successor, logits, u, loss = learner.ensemble_step(state, data, 0, heights, rep.nominal_error)
        self.assertTrue((u > 0).all())
        loss.mean().backward()
        for head in (model.delta_head, model.contact_head):
            norms = head.weight.grad.reshape(5, -1).norm(dim=1)
            self.assertTrue((norms[:4] > 0).all())
            self.assertEqual(norms[-1].item(), 0.0)
        torch.testing.assert_close(
            model.predict_transition(state, action, action, heights, learner.context), (successor, logits)
        )
        _, _, (v, c), _, contacts = model.predict_transition(
            state, action, action, heights, learner.context, members=True, split_disagreement=True
        )
        torch.testing.assert_close(v + c, u, rtol=0, atol=0)
        torch.testing.assert_close(c, contacts.sigmoid().var(1, correction=0).mean(-1))
