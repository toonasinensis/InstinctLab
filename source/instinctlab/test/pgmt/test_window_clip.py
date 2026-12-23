"""Per-window BPTT gradient clipping (policy.window_clip) on a toy differentiable rollout."""

import os
import tempfile
from dataclasses import replace
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import unittest
from tensordict import TensorDict
from types import SimpleNamespace
from torch import nn

from instinctlab.tasks.shadowing.pgmt.selection import CLIP_DIRECTIONS
from instinctlab.tasks.shadowing.pgmt.supermimic.config import PolicyLearnerCfg, SuperMimicCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.distributed import distributed_objective
from instinctlab.tasks.shadowing.pgmt.supermimic.envs.pgmt_world_model_env import PGMTWorldModelEnv
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_survival import SurvivalReplay, survival_rows
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_policy_learner import (
    configure_retained_backward,
    WINDOW_CLIP_FAMILIES,
    WINDOW_CLIP_LEVELS,
    WINDOW_CLIP_MOTIONS,
    WINDOW_CLIP_PHASES,
    PGMTActorCriticPolicyLearner as PolicyLearner,
)

B, H, D, A = 12, 5, 3, 2


class ToyEnv:
    """s' = s + tanh(W s + U a); kinked reward so per-window gradients differ a lot."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.W = torch.randn(D, D, generator=g) * 0.5
        self.U = torch.randn(A, D, generator=g)

    def reset(self, inputs):
        self.s = inputs["data", "state"][:, 0]
        self.rows, self.rewards = [self.s], []
        return {"actor": self.s}

    def step(self, action):
        self.s = self.s + torch.tanh(self.s @ self.W + action @ self.U)
        self.rewards.append(-(self.s.abs().sum(-1)) - 4.0 * torch.relu(self.s[:, 0] - 0.2).square())
        self.rows.append(self.s)
        return {"actor": self.s}, None, None, None

    def evaluate_trajectory(self):
        rewards = torch.stack(self.rewards, 1)
        return dict(
            features=torch.stack(self.rows, 1),
            rewards=rewards,
            survival=torch.ones_like(rewards),
            valid=torch.ones(len(rewards), dtype=torch.bool),
            reward_means=rewards.mean(),
        )


class Policy:
    def __init__(self, network):
        self.network = network

    def __call__(self, observation):
        return self.network(observation)


def make_learner(mode, median=None, mult=2.0, **window):
    torch.manual_seed(1)
    learner = PolicyLearner.__new__(PolicyLearner)
    learner.cfg = PolicyLearnerCfg(horizon=H, window_clip=mode, window_clip_mult=mult, window_clip_decay=0.5, **window)
    learner.policy = Policy(nn.Sequential(nn.Linear(D, 8), nn.Tanh(), nn.Linear(8, A)))
    learner.wm_env = ToyEnv()
    learner.value = nn.Linear(D, 1)
    learner.value_forward = lambda x: learner.value(x).squeeze(-1)
    learner.objective_forward = learner.objective
    learner.actor_objective = learner.imagine
    learner.recompute_objective = learner._window_clip_surrogate
    params = list(learner.policy.network.parameters())
    learner.actor_optimizer = SimpleNamespace(optimizers=[torch.optim.SGD(params, lr=0.0)])
    learner.actor_cfg = SimpleNamespace(max_grad_norm=1e9, clip_grad_value=0.0)
    learner.window_clip_median = torch.zeros(WINDOW_CLIP_FAMILIES) if median is None else median.clone()
    learner.window_clip_level = torch.zeros(WINDOW_CLIP_FAMILIES, WINDOW_CLIP_LEVELS)
    learner.window_clip_level_seen = torch.zeros(WINDOW_CLIP_FAMILIES, WINDOW_CLIP_LEVELS)
    learner.window_clip_phase = torch.zeros(WINDOW_CLIP_MOTIONS, WINDOW_CLIP_PHASES)
    learner.window_clip_phase_frames = max(1, round(learner.cfg.window_clip_phase_seconds * 50))
    learner.window_clip_floor = torch.full((WINDOW_CLIP_FAMILIES, WINDOW_CLIP_LEVELS), float("-inf"))
    learner._window_clip = None
    return learner


def make_inputs(seed=2):
    g = torch.Generator().manual_seed(seed)
    state = torch.randn(B, 2, D, generator=g)
    family = torch.tensor([0, 2, 4] * (B // 3))[:, None].repeat(1, 2)
    level = torch.tensor([1, 1, 7, 7] * (B // 4))[:, None].repeat(1, 2)  # stairs rows get levels 1 and 7
    motion = (torch.arange(B) % 2)[:, None].repeat(1, 2)
    frame = (torch.arange(B) * 20)[:, None] + torch.arange(2)  # 1 s phase bins 0..4
    data = TensorDict(dict(state=state, family=family, level=level, motion=motion, frame=frame), batch_size=[])
    return TensorDict(dict(data=data), batch_size=[])


def cells(inputs):
    data = inputs["data"]
    return data["family"][:, 0], data["level"][:, 0], data["motion"][:, 0], data["frame"][:, 0] // 50


def grads(learner):
    return torch.cat([p.grad.flatten() for p in learner.policy.network.parameters()])


def reference(learner, inputs, weights_fn, terminal_scale=1.0):
    """Independent reference: per-window action-gradient norms through additive action offsets, then
    the gradient of the weighted mean loss."""
    net = learner.policy.network
    env = learner.wm_env
    bias = torch.zeros(B, H, A, requires_grad=True)
    obs = env.reset(inputs)
    for t in range(H):
        obs, *_ = env.step(net(obs["actor"]) + bias[:, t])
    traj = env.evaluate_trajectory()
    feats = traj.pop("features")
    terminal = learner.value_forward(feats[:, -1])
    terminal = terminal_scale * terminal + (1 - terminal_scale) * terminal.detach()
    with torch.no_grad():
        values = learner.value_forward(feats)
    discount = (learner.cfg.gamma * traj["survival"]).cumprod(1)
    before = torch.cat((discount.new_ones(B, 1), discount[:, :-1]), 1)
    objective = (before * traj["rewards"]).sum(1) + discount[:, -1] * terminal
    loss_rows = -objective / B
    gb, = torch.autograd.grad(loss_rows.sum(), bias, retain_graph=True)
    norm = gb.flatten(1).norm(dim=1)
    weight = weights_fn(norm)
    g = torch.autograd.grad((loss_rows * weight).sum(), list(net.parameters()))
    return torch.cat([x.flatten() for x in g]), norm


class WindowClipTests(unittest.TestCase):
    def test_off_matches_plain_gradient(self):
        learner = make_learner("none")
        inputs = make_inputs()
        expected, _ = reference(learner, inputs, lambda n: torch.ones_like(n))
        result = learner._train_batch(inputs)
        torch.testing.assert_close(grads(learner), expected, rtol=1e-5, atol=1e-7)
        self.assertFalse(any(k.startswith("WindowClip/") for k in result))

    def test_first_update_does_not_clip_and_seeds_family_medians(self):
        for mode in ("suffix", "exact"):
            learner = make_learner(mode)
            inputs = make_inputs()
            expected, norm = reference(learner, inputs, lambda n: torch.ones_like(n))
            result = learner._train_batch(inputs)
            torch.testing.assert_close(grads(learner), expected, rtol=1e-5, atol=1e-7)
            family = inputs["data", "family"][:, 0]
            for f in (0, 2, 4):
                torch.testing.assert_close(learner.window_clip_median[f], norm[family == f].quantile(0.5))
            self.assertEqual(float(learner.window_clip_median[1]), 0.0)
            self.assertEqual(float(result["WindowClip/clipped_fraction"]), 0.0)

    def test_exact_equals_weighted_objective(self):
        probe = make_learner("none")
        _, norm = reference(probe, make_inputs(), lambda n: torch.ones_like(n))
        family = make_inputs()["data", "family"][:, 0]
        median = torch.zeros(WINDOW_CLIP_FAMILIES)
        for f in (0, 2, 4):
            median[f] = norm[family == f].quantile(0.3)  # forces clipping of most windows
        learner = make_learner("exact", median)
        threshold = 2.0 * median[family]
        expected, _ = reference(learner, make_inputs(), lambda n: (threshold / n).clamp(max=1.0))
        result = learner._train_batch(make_inputs())
        torch.testing.assert_close(grads(learner), expected, rtol=1e-5, atol=1e-7)
        self.assertGreater(float(result["WindowClip/clipped_fraction"]), 0.0)

    def test_suffix_bounds_each_window_and_keeps_unclipped_windows(self):
        probe = make_learner("none")
        _, norm = reference(probe, make_inputs(), lambda n: torch.ones_like(n))
        family = make_inputs()["data", "family"][:, 0]
        median = torch.zeros(WINDOW_CLIP_FAMILIES)
        for f in (0, 2, 4):
            median[f] = norm[family == f].quantile(0.5)
        learner = make_learner("suffix", median)
        learner._train_batch(make_inputs())
        weights = (2.0 * median[family] / norm).clamp(max=1.0)
        if bool((weights == 1).all()):
            self.skipTest("toy batch has no window above the threshold")
        # Windows below threshold everywhere contribute exactly as in the plain gradient, so the clipped
        # update must differ from the plain one only through clipped windows.
        expected_plain, _ = reference(make_learner("none"), make_inputs(), lambda n: torch.ones_like(n))
        self.assertFalse(torch.allclose(grads(learner), expected_plain))
        # A very large multiplier disables clipping and recovers the plain gradient.
        loose = make_learner("suffix", median, mult=1e9)
        loose._train_batch(make_inputs())
        torch.testing.assert_close(grads(loose), expected_plain, rtol=1e-5, atol=1e-7)

    def test_suffix_hook_scales_by_suffix_norm(self):
        threshold = torch.tensor([1.0, 10.0])
        energy = torch.zeros(2)
        hook = PolicyLearner._suffix_hook(threshold, energy)
        out_late = hook(torch.tensor([[3.0, 4.0], [3.0, 4.0]]))  # suffix norm 5
        torch.testing.assert_close(out_late, torch.tensor([[0.6, 0.8], [3.0, 4.0]]))
        out_early = hook(torch.tensor([[0.0, 0.0], [12.0, 0.0]]))  # suffix norms 5 and 13
        torch.testing.assert_close(out_early, torch.tensor([[0.0, 0.0], [12.0 * 10 / 13, 0.0]]))

    def test_suffix_protects_failures_within_policy_horizon(self):
        learner = make_learner("suffix", torch.full((WINDOW_CLIP_FAMILIES,), 1e-5))
        learner.cfg = replace(learner.cfg, window_clip_keep_failures=True)
        inputs = make_inputs()
        failure = torch.zeros(B, H + 1, dtype=torch.bool)
        failure[0, H - 1] = True
        failure[1, H] = True
        inputs["data", "failure"] = failure

        learner.imagine(inputs)
        torch.testing.assert_close(learner._window_clip["threshold"].isinf(), torch.arange(B) == 0)
        result = learner._train_batch(inputs)
        torch.testing.assert_close(result["WindowClip/protected_failure_fraction"], torch.tensor(1 / B))
        self.assertGreater(float(result["WindowClip/clipped_fraction"]), 0.0)

    def test_l3b_uses_level_without_phase_on_compact_replay(self):
        learner = make_learner(
            "suffix", window_clip_threshold="context", window_clip_phase_rate=0.0,
            window_clip_max_fraction=0.25, terminal_value_gradient=0.5,
        )
        inputs = make_inputs()
        for key, value in inputs["data"].items():
            inputs["data", key] = value[:, :1]
        for _ in range(2):
            learner._train_batch(inputs)
        self.assertTrue(learner.window_clip_level_seen.any())
        self.assertTrue(learner.window_clip_floor.isfinite().any())
        self.assertFalse(learner.window_clip_phase.any())

    def test_context_first_update_does_not_clip_and_seeds_tables(self):
        for mode in ("suffix", "exact"):
            learner = make_learner(mode, window_clip_threshold="context")
            inputs = make_inputs()
            expected, norm = reference(learner, inputs, lambda n: torch.ones_like(n))
            result = learner._train_batch(inputs)
            torch.testing.assert_close(grads(learner), expected, rtol=1e-5, atol=1e-7)
            self.assertEqual(float(result["WindowClip/clipped_fraction"]), 0.0)
            family, level, motion, phase = cells(inputs)
            log_norm = norm.log()
            for f in range(WINDOW_CLIP_FAMILIES):
                for l in range(WINDOW_CLIP_LEVELS):
                    mask = (family == f) & (level == l)
                    seen = bool(mask.any())
                    self.assertEqual(float(learner.window_clip_level_seen[f, l]), float(seen))
                    want = log_norm[mask].quantile(0.5) if seen else torch.tensor(0.0)
                    torch.testing.assert_close(learner.window_clip_level[f, l], want)
            residual = log_norm - learner.window_clip_level[family, level]
            rate = learner.cfg.window_clip_phase_rate
            for m in range(2):
                for p in range(WINDOW_CLIP_PHASES):
                    mask = (motion == m) & (phase == p)
                    n = int(mask.sum())
                    signs = (2 * (residual[mask] > 0).float() - 1).sum()
                    want = rate * signs / (n + 16.0)
                    torch.testing.assert_close(learner.window_clip_phase[m, p], want, rtol=1e-5, atol=1e-7)
            self.assertEqual(float(learner.window_clip_phase[2:].abs().sum()), 0.0)

    def test_context_threshold_and_exact_weights(self):
        for soft in (False, True):
            probe = make_learner("none")
            inputs = make_inputs()
            _, norm = reference(probe, inputs, lambda n: torch.ones_like(n))
            family, level, motion, phase = cells(inputs)
            learner = make_learner("exact", window_clip_threshold="context", window_clip_soft=soft)
            learner.window_clip_level[family, level] = norm.log() - 0.3  # every observed cell seen
            learner.window_clip_level_seen[family, level] = 1.0
            learner.window_clip_level_seen[4, 7] = 0.0  # one unseen cell: never clipped
            learner.window_clip_phase[motion, phase] = 0.1 * motion.float()
            learner.imagine(inputs)
            want = 2.0 * (learner.window_clip_level[family, level] + learner.window_clip_phase[motion, phase]).exp()
            want = torch.where((family == 4) & (level == 7), torch.full_like(want, float("inf")), want)
            torch.testing.assert_close(learner._window_clip["threshold"], want)
            learner._window_clip = None
            if soft:
                weight = lambda n: torch.rsqrt(1 + (n / want).square())
            else:
                weight = lambda n: (want / n).clamp(max=1.0)
            expected, _ = reference(learner, inputs, weight)
            result = learner._train_batch(inputs)
            torch.testing.assert_close(grads(learner), expected, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(result["WindowClip/clipped_fraction"], (norm > want).float().mean())
            stairs_high = (family == 2) & (level >= 5)
            torch.testing.assert_close(
                result["WindowClip/clipped_fraction_stairs_L5_9"], (norm > want)[stairs_high].float().mean()
            )

    def test_suffix_hook_soft_scaling(self):
        threshold = torch.tensor([1.0, float("inf")])
        energy = torch.zeros(2)
        hook = PolicyLearner._suffix_hook(threshold, energy, soft=True)
        out = hook(torch.tensor([[3.0, 4.0], [3.0, 4.0]]))  # suffix norm 5
        torch.testing.assert_close(out, torch.tensor([[3.0, 4.0], [3.0, 4.0]]) * torch.tensor([[26**-0.5], [1.0]]))

    def test_context_update_leaves_unvisited_cells(self):
        learner = make_learner("suffix", window_clip_threshold="context")
        learner.window_clip_level[2, 3] = 1.5
        learner.window_clip_level_seen[2, 3] = 1.0
        learner.window_clip_phase[5, 9] = -0.25
        norm = torch.tensor([2.0, 4.0])
        args = dict(level=torch.tensor([3, 3]), motion=torch.tensor([0, 0]), phase=torch.tensor([0, 0]))
        learner._update_window_clip(norm, torch.ones(2), torch.tensor([2, 2]), **args)
        median = norm.log().quantile(0.5)
        torch.testing.assert_close(learner.window_clip_level[2, 3], 0.5 * 1.5 + 0.5 * median)
        self.assertEqual(float(learner.window_clip_level_seen.sum()), 1.0)
        torch.testing.assert_close(learner.window_clip_phase[5, 9], torch.tensor(-0.25))
        residual = norm.log() - learner.window_clip_level[2, 3]
        signs = (2 * (residual > 0).float() - 1).sum()
        torch.testing.assert_close(learner.window_clip_phase[0, 0], 0.02 * signs / (2 + 16.0))

    def test_context_phase_tracks_residual_median(self):
        # A phase whose windows sit 1.0 above their (family, level) median, with a few tiny-gradient windows:
        # b converges to the residual median (about 1.0), not the mean dragged down by the tiny ones.
        learner = make_learner("suffix", window_clip_threshold="context")
        learner.cfg = replace(learner.cfg, window_clip_phase_rate=0.05)
        g = torch.Generator().manual_seed(0)
        family, level = torch.full((256,), 2), torch.full((256,), 6)
        motion, phase = (torch.arange(256) < 128).long(), torch.zeros(256, dtype=torch.long)
        for _ in range(400):
            log_norm = torch.randn(256, generator=g) * 0.3 + torch.where(motion == 1, 1.0, 0.0)
            log_norm[:8] = -12.0  # windows that end almost at once
            learner._update_window_clip(log_norm.exp(), torch.ones(256), family, level=level, motion=motion, phase=phase)
        a, b = learner.window_clip_level[2, 6], learner.window_clip_phase[:2, 0]
        self.assertLess(abs(float(b[1] - b[0]) - 1.0), 0.15)
        self.assertLess(abs(float(a + b[0])), 0.15)
        self.assertLess(abs(float(a + b[1]) - 1.0), 0.15)

    def test_max_fraction_floor_bounds_clipped_share_after_a_jump(self):
        for kind in ("family", "context"):
            learner = make_learner("exact", window_clip_threshold=kind, window_clip_max_fraction=0.25)
            g = torch.Generator().manual_seed(0)
            n = 400
            family, level = torch.full((n,), 2), torch.full((n,), 6)
            motion, phase = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
            args = dict(level=level, motion=motion, phase=phase)
            for _ in range(50):  # stable regime: |g| ~ exp(N(0, 0.5))
                norm = (torch.randn(n, generator=g) * 0.5).exp()
                threshold = learner._window_clip_threshold(family, level, motion, phase)
                learner._update_window_clip(norm, torch.ones(n), family, threshold=threshold, **args)
            jumped = (torch.randn(n, generator=g) * 0.5 + 2.0).exp()  # every norm x e^2
            threshold = learner._window_clip_threshold(family, level, motion, phase)
            learner._update_window_clip(jumped, torch.ones(n), family, threshold=threshold, **args)
            self.assertGreater(float((jumped > threshold).float().mean()), 0.8)  # EMA lags: almost all clipped
            again = (torch.randn(n, generator=g) * 0.5 + 2.0).exp()
            threshold = learner._window_clip_threshold(family, level, motion, phase)
            self.assertLess(float((again > threshold).float().mean()), 0.35)  # floor from the previous update

            off = make_learner("exact", window_clip_threshold=kind)
            self.assertTrue(bool(off.window_clip_floor.isinf().all()))
            torch.testing.assert_close(
                off._window_clip_threshold(family, level, motion, phase),
                torch.full((n,), float("inf")),
            )

    def test_ema_skips_absent_families(self):
        learner = make_learner("suffix", torch.tensor([1.0, 3.0] + [0.0] * (WINDOW_CLIP_FAMILIES - 2)))
        norm = torch.tensor([2.0, 4.0, 6.0])
        learner._update_window_clip(norm, torch.ones(3), torch.tensor([0, 0, 2]))
        torch.testing.assert_close(learner.window_clip_median[:3], torch.tensor([0.5 * 1.0 + 0.5 * 3.0, 3.0, 6.0]))

    def test_terminal_value_gradient_scale(self):
        inputs = make_inputs()
        for scale in (0.0, 0.5):
            for mode in ("none", "exact"):
                learner = make_learner(mode)
                learner.cfg = replace(learner.cfg, terminal_value_gradient=scale)
                expected, _ = reference(learner, inputs, lambda n: torch.ones_like(n), terminal_scale=scale)
                learner._train_batch(inputs)
                torch.testing.assert_close(grads(learner), expected, rtol=1e-5, atol=1e-7)
        learner = make_learner("none")
        full, _ = reference(learner, inputs, lambda n: torch.ones_like(n))
        none, _ = reference(learner, inputs, lambda n: torch.ones_like(n), terminal_scale=0.0)
        self.assertGreater((full - none).norm(), 1e-4)

    def test_retained_backward_uses_a_separate_cache_key(self):
        from torch._functorch import config as fc
        from torch.compiler import config as cc

        with fc.patch(donated_buffer=True), cc.patch(cache_key_tag="control"):
            configure_retained_backward()
            configure_retained_backward()
            self.assertEqual(cc.cache_key_tag, "control-pgmt-r6-retained-v1")
            self.assertFalse(fc.donated_buffer)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            SuperMimicCfg(policy=PolicyLearnerCfg(window_clip="bogus")).validate()
        with self.assertRaises(ValueError):
            SuperMimicCfg(policy=PolicyLearnerCfg(window_clip="suffix", value_gradient_weight=0.1)).validate()
        SuperMimicCfg(policy=PolicyLearnerCfg(window_clip="exact")).validate()
        with self.assertRaises(ValueError):
            SuperMimicCfg(policy=PolicyLearnerCfg(window_clip="suffix", window_clip_threshold="bogus")).validate()
        with self.assertRaises(ValueError):
            SuperMimicCfg(policy=PolicyLearnerCfg(window_clip="suffix", window_clip_phase_seconds=0.0)).validate()
        SuperMimicCfg(policy=PolicyLearnerCfg(window_clip="suffix", window_clip_threshold="context")).validate()
        self.assertEqual(PolicyLearnerCfg().window_clip_threshold, "family")
        self.assertFalse(PolicyLearnerCfg().window_clip_soft)
        with self.assertRaises(ValueError):
            SuperMimicCfg(policy=PolicyLearnerCfg(window_clip="suffix", window_clip_max_fraction=1.0)).validate()
        self.assertEqual(PolicyLearnerCfg().window_clip_max_fraction, 0.0)
        self.assertEqual(PolicyLearnerCfg().terminal_value_gradient, 1.0)
        with self.assertRaises(ValueError):
            SuperMimicCfg(policy=PolicyLearnerCfg(terminal_value_gradient=1.5)).validate()
        SuperMimicCfg(policy=PolicyLearnerCfg(window_clip="suffix", terminal_value_gradient=0.0)).validate()
        self.assertEqual(PolicyLearnerCfg().window_clip, "none")


class RiskEnv(PGMTWorldModelEnv):
    """Exercise the actual replay path, including action history, noise and support."""

    def __init__(self, n):
        identity = nn.Identity()
        self.representation = SimpleNamespace(extract_aux_state=identity, represent=identity, joint_state=identity)
        self.execution = SimpleNamespace(wm_recompute=False)
        self.xi = torch.zeros(n, 1)
        self.dynamics = self.mdp = self.rewards = self
        self.observation_layout = {"terrain": slice(0, 1)}
        self.step_forward, self.features_forward = self.transition, self.features
        self.bodies_forward = lambda state, ids: (state,)

    def predict_transition(self, state, action, previous, terrain, xi, recompute):
        return state + torch.cat((action - 0.2 * previous, terrain), 1).tanh(), None

    def support_from_state(self, state, support, context, ids):
        return support * 0.5 + state[:, 0], context["reference_valid"]

    def proprioception(self, state, action, ids, noise):
        return state + noise["x"]

    def observations(self, state, history, support, context, noise):
        return state + 0.1 * history.mean(1) + noise["x"] + support[:, None], context["reference_valid"]

    def value_features(self, state, *args):
        return state

    def soft_survival(self, states, supports, contexts, bodies):
        return (2.0 + 0.1 * supports - bodies[0][:, 1]).sigmoid()

    def evaluate_trajectory(self):
        features = torch.stack(self.states, 1)
        states = features[:, 1:].flatten(0, 1)
        rewards = -features[:, 1:].square().mean(-1)
        survival = self.soft_survival(states, torch.stack(self.supports, 1).flatten(), {}, (states,))
        return dict(
            features=features,
            rewards=rewards,
            survival=survival.view_as(rewards),
            valid=self.valid,
            reward_means=rewards.detach().mean(),
        )


def risk_batch(n, seed=14):
    rng = torch.Generator().manual_seed(seed)
    data = TensorDict(
        dict(
            state=torch.randn(n, 1, D, generator=rng),
            history=torch.zeros(n, 1, 2, D),
            support=torch.zeros(n, 1),
            previous_action=torch.zeros(n, 1, A),
            env_id=torch.arange(n),
            motion=torch.zeros(n, 1),
            frame=torch.zeros(n, 1),
            family=torch.full((n, 1), 2),
            level=torch.full((n, 1), 8),
        ),
        batch_size=[],
    )
    contexts = TensorDict(
        {key: torch.ones(H + 1, n) for key in ("ref_position", "ref_rotation", "ref_body_position", "family", "level")},
        batch_size=[H + 1, n],
    )
    contexts["reference_valid"] = torch.ones(H + 1, n, dtype=torch.bool)

    def noise(k):
        return TensorDict({"x": torch.randn(k, n, D, generator=rng) * 0.03}, batch_size=[k, n])

    return TensorDict(
        dict(
            data=data,
            prev_action=data["previous_action"][:, 0],
            sim_ctx=torch.zeros(n, 1),
            contexts=contexts,
            observation_noise=noise(H + 1),
            proprio_noise=noise(H),
        ),
        batch_size=[],
    )


def risk_learner(n, dynamic, split):
    learner = make_learner(
        "suffix",
        batch_size=n,
        window_clip_threshold="context",
        window_clip_phase_rate=0.0,
        window_clip_dynamic=dynamic,
        window_clip_split_survival=split,
        terminal_value_gradient=0.5,
    )
    learner.wm_env = RiskEnv(n)
    if dynamic:
        learner.window_clip_p85 = torch.zeros(5)
    if split:
        learner.survival_replay = SurvivalReplay(learner.wm_env, torch.device("cpu"), False)
        learner.actor_objective = learner._sparse_objective
    return learner


def dense_reference(learner, batch, limit):
    """Differentiate two full batches independently. No replay, surrogate or reused graph."""

    def component(survival_only):
        wm = learner.wm_env
        obs = wm.reset(batch)
        energy = torch.zeros(len(obs))
        for _ in range(H):
            action = learner.policy(obs["actor"])
            action.register_hook(learner._suffix_hook(limit, energy))
            obs, *_ = wm.step(action)
        trajectory = wm.evaluate_trajectory()
        reward, survival = trajectory["rewards"], trajectory["survival"]
        value = learner.value_forward(trajectory["features"][:, -1])
        value = 0.5 * (value + value.detach())
        p = 1 - survival.detach().prod(1)
        selected = torch.zeros_like(p, dtype=torch.bool)
        selected[torch.topk(p * (1 - p), len(p) // 32).indices] = True
        if survival_only:
            reward, value = reward.detach(), value.detach()
        keep = selected if survival_only else ~selected
        discount = (torch.where(keep[:, None], survival, survival.detach()) * learner.cfg.gamma).cumprod(1)
        total = reward[:, 0] + (discount[:, :-1] * reward[:, 1:]).sum(1) + discount[:, -1] * value
        parts = torch.autograd.grad(-total.mean(), learner.policy.network.parameters())
        return torch.cat([g.flatten() for g in parts]), energy

    primary, main_energy = component(False)
    extra, extra_energy = component(True)
    assert extra.norm() > 0
    return primary + extra, (main_energy + extra_energy).sqrt()


def sparse_worker(rank, directory):
    torch.set_num_threads(1)
    learner = risk_learner(64, True, True)
    learner.window_clip_level_seen.fill_(1)
    learner.window_clip_level.fill_(torch.tensor(0.0005).log())
    learner.window_clip_p85.fill_(1.0)
    batch = risk_batch(64, seed=42 + rank)
    expected, norm = dense_reference(learner, batch, torch.tensor(0.002))
    dist.init_process_group("gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2)
    try:
        learner.actor_objective = distributed_objective(learner.policy.network, learner._sparse_objective)
        learner._train_batch(batch)
        dist.all_reduce(expected)
        torch.testing.assert_close(grads(learner), expected / 2, rtol=1e-5, atol=1e-7)
        norms = [torch.empty_like(norm) for _ in range(2)]
        dist.all_gather(norms, norm)
        torch.testing.assert_close(learner.window_clip_p85[3], torch.cat(norms).quantile(0.85))

        # Both ranks have fewer than 96 windows per direction. Pool only after the global gather.
        learner.cfg = replace(learner.cfg, window_clip_grouping="direction")
        # Reset the EMA and dynamic floor to reproduce the dense reference's 0.002 threshold.
        learner.window_clip_level.fill_(torch.tensor(0.0005).log())
        learner.window_clip_p85 = torch.ones(2, 5)
        batch = risk_batch(64, seed=42 + rank)
        row = CLIP_DIRECTIONS.index(("stairs_up", "stairs_down")[rank])
        batch["data", "clip_direction"] = torch.full((64, 1), row)
        learner._train_batch(batch)
        torch.testing.assert_close(grads(learner), expected / 2, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(learner.window_clip_p85[:, 3], torch.cat(norms).quantile(0.85).expand(2))
    finally:
        dist.destroy_process_group()


class SparseClippingTests(unittest.TestCase):
    def test_split_survival_includes_velocity_gradient_once(self):
        from unittest.mock import patch
        from instinctlab.tasks.shadowing.pgmt.supermimic.learners import pgmt_policy_learner

        batch = risk_batch(64)
        base, split = (risk_learner(64, True, True) for _ in range(2))
        base._train_batch(batch)
        network = split.policy.network
        split.policy.normalizer = nn.Identity()
        network.estimate_velocity = lambda x: network(x)
        # The toy state has no quaternion. Supply a fixed body velocity for both paths.
        target = torch.ones(64, A)
        initial = split.wm_env.reset(batch)["actor"]
        loss = (network(initial) - target).square().mean()
        extra = torch.cat([g.flatten() for g in torch.autograd.grad(loss, network.parameters())])
        with patch.object(pgmt_policy_learner, "quat_apply_inverse", return_value=target):
            result = split._train_batch(batch)
        torch.testing.assert_close(result["velocity_loss"], loss)
        torch.testing.assert_close(grads(split), grads(base) + extra, rtol=1e-5, atol=1e-6)

    def test_split_ddp_matches_dense_reference_and_global_percentile(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(sparse_worker, args=(directory,), nprocs=2)

    def test_all_windows_without_clipping_match_joint_gradient(self):
        from unittest.mock import patch
        from instinctlab.tasks.shadowing.pgmt.supermimic.learners import pgmt_policy_learner

        batch = risk_batch(64)
        joint, split = risk_learner(64, False, False), risk_learner(64, False, True)
        joint._train_batch(batch)
        with patch.object(pgmt_policy_learner, "survival_rows", return_value=torch.arange(64)):
            result = split._train_batch(batch)
        self.assertEqual(result["WindowClip/split_fraction"], 1.0)
        torch.testing.assert_close(grads(split), grads(joint), rtol=1e-5, atol=1e-6)

    def test_selection_and_stair_bounds(self):
        risk = torch.linspace(0, 1, 4096)
        rows = survival_rows(risk)
        self.assertEqual(rows.unique().numel(), 128)
        self.assertEqual(int((rows < 2048).sum()), 64)
        self.assertLess(float((risk[rows] - 0.5).abs().max()), 0.02)
        p85 = PolicyLearner._stair_p85(torch.ones(191), torch.tensor([5] * 96 + [6] * 95))
        torch.testing.assert_close(p85, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))
        levels = torch.tensor([4, 5, 6, 5])
        new = PolicyLearner._raise_stair_threshold(torch.ones(4), torch.tensor([2, 2, 2, 1]), levels, 3 * p85)
        torch.testing.assert_close(new, torch.tensor([1.0, 2.0, 1.0, 1.0]))

    def test_directional_clipping_keeps_original_family(self):
        learner = risk_learner(384, True, False)
        learner.cfg = replace(learner.cfg, window_clip_grouping="direction", window_clip_max_fraction=0.25)
        learner.window_clip_p85 = torch.zeros(2, 5)
        batch = risk_batch(384)
        names = ("stairs_up", "stairs_down", "slope_up", "slope_down")
        rows = [CLIP_DIRECTIONS.index(name) for name in names]
        batch["data", "clip_direction"] = torch.tensor(rows, dtype=torch.uint8).repeat_interleave(96)[:, None]
        batch["data", "family"][192:] = 1
        original = batch["data", "family"].clone()
        stats = learner._train_batch(batch)
        torch.testing.assert_close(batch["data", "family"], original)
        self.assertEqual(int(learner.window_clip_level_seen.count_nonzero()), 4)
        self.assertTrue(learner.window_clip_floor[rows, 8].isfinite().all())
        for name in names:
            self.assertIn(f"WindowClip/median_{name}", stats)
        self.assertTrue((learner.window_clip_p85[:, 3] > 0).all())

    def test_directional_stairs_use_same_level_fallback_only(self):
        up, down = (CLIP_DIRECTIONS.index(name) for name in ("stairs_up", "stairs_down"))
        cells = torch.tensor([5] * 192 + [6] * 128 + [7] * 95)
        groups = torch.tensor([up] * 96 + [down] * 96 + [up] * 96 + [down] * 32 + [up] * 95)
        sizes = torch.where(groups == up, 1.25, 3.0)
        p85 = PolicyLearner._stair_p85(sizes, cells, groups)
        torch.testing.assert_close(p85, torch.tensor([[1.25, 1.25, 0, 0, 0], [3.0, 3.0, 0, 0, 0]]))
        raised = PolicyLearner._raise_stair_threshold(
            torch.ones(4), torch.tensor([up, down, down, 1]), torch.tensor([5, 5, 4, 5]), p85
        )
        torch.testing.assert_close(raised, torch.tensor([1.25, 2.0, 1.0, 1.0]))

    def test_unclipped_split_matches_joint_gradient_and_targets(self):
        batch = risk_batch(128)
        joint = risk_learner(128, False, False)
        expected = joint._train_batch(batch)
        for dynamic, split in ((True, False), (False, True), (True, True)):
            learner = risk_learner(128, dynamic, split)
            SuperMimicCfg(policy=learner.cfg).validate()
            result = learner._train_batch(batch)
            torch.testing.assert_close(grads(learner), grads(joint), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(result["targets"], expected["targets"])
            if split:
                self.assertEqual(result["WindowClip/split_fraction"], 1 / 32)
                self.assertEqual(result["WindowClip/replay_survival_max_error"], 0)
            if dynamic:
                self.assertGreater(learner.window_clip_p85[3], 0)
                self.assertEqual(result["WindowClip/raised_fraction"], 0)
                learner.window_clip_level.fill_(-12)
                self.assertEqual(learner._train_batch(batch)["WindowClip/raised_fraction"], 1)

    def test_dynamic_state_roundtrip(self):
        learner = risk_learner(128, True, False)
        learner.ema = nn.Linear(D, A)
        learner._actor_update = learner._critic_update = None
        learner.actor_optimizer = learner.actor_optimizer.optimizers[0]
        learner.value_optimizer = torch.optim.Adam(learner.value.parameters())
        learner.actor_updates = learner.critic_updates = 1
        table = learner.window_clip_p85
        table.copy_(torch.arange(5.0))
        saved = learner.state_dict()
        table.zero_()
        learner.load_state_dict(saved)
        self.assertIs(table, learner.window_clip_p85)
        torch.testing.assert_close(table, torch.arange(5.0))

    def test_invalid_options(self):
        policy = risk_learner(128, False, True).cfg
        for changes in (
            dict(batch_size=33),
            dict(window_clip="exact"),
            dict(window_clip_soft=True),
            dict(window_clip_grouping="bad"),
        ):
            with self.assertRaises(ValueError):
                SuperMimicCfg(policy=replace(policy, **changes)).validate()


def distributed_worker(rank, directory, mode, threshold_kind="family"):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2)
    try:
        median = torch.zeros(WINDOW_CLIP_FAMILIES)
        median[[0, 2, 4]] = torch.tensor([0.02, 0.03, 0.02])
        learner = make_learner(mode, median, window_clip_threshold=threshold_kind, window_clip_max_fraction=0.25)
        original_update = learner._update_window_clip

        def remember(norm, *args, **kwargs):
            learner._last_norm = norm.clone()
            return original_update(norm, *args, **kwargs)

        learner._update_window_clip = remember
        if threshold_kind == "context":
            learner.window_clip_level[[0, 2, 4]] = torch.tensor([0.02, 0.03, 0.02]).log()[:, None]
            learner.window_clip_level_seen[[0, 2, 4]] = 1.0
        network = learner.policy.network
        learner.actor_objective = distributed_objective(network, learner.imagine)
        learner.recompute_objective = distributed_objective(network, learner._window_clip_surrogate)
        inputs = make_inputs(seed=10 + rank)
        family = inputs["data", "family"][:, 0]
        if mode == "exact":
            threshold = 2.0 * median[family]
            local, _ = reference(learner, inputs, lambda n: (threshold / n).clamp(max=1.0))
            expected = local.clone()
            dist.all_reduce(expected)
            expected /= 2
        learner._train_batch(inputs)
        got = grads(learner)
        other = got.clone()
        dist.broadcast(other, src=0)
        torch.testing.assert_close(got, other, rtol=0, atol=0)
        # threshold tables are updated from the gathered global batch, so they are identical on every rank
        for table in (learner.window_clip_median, learner.window_clip_level, learner.window_clip_phase, learner.window_clip_floor):
            reference_table = table.clone()
            dist.broadcast(reference_table, src=0)
            torch.testing.assert_close(table, reference_table, rtol=0, atol=0)
        if threshold_kind == "family":
            # stairs median: EMA (decay 0.5) of 0.03 and the median over both ranks' stairs windows
            norms = [torch.zeros(B) for _ in range(2)]
            dist.all_gather(norms, learner._last_norm)
            fam_all = torch.cat([make_inputs(seed=10 + r)["data", "family"][:, 0] for r in range(2)])
            want = 0.5 * 0.03 + 0.5 * torch.cat(norms)[fam_all == 2].quantile(0.5)
            torch.testing.assert_close(learner.window_clip_median[2], want)
        if mode == "exact":
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-7)
    finally:
        dist.destroy_process_group()


class DistributedWindowClipTests(unittest.TestCase):
    def test_two_rank_gradients_are_reduced(self):
        for mode in ("suffix", "exact"):
            for kind in ("family", "context"):
                with tempfile.TemporaryDirectory() as directory:
                    mp.spawn(distributed_worker, args=(directory, mode, kind), nprocs=2)


if __name__ == "__main__":
    unittest.main()
