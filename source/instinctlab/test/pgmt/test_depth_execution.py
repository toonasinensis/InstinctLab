"""Execution profiles must preserve the D0 camera, replay and optimization contracts."""

import torch
import unittest
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.supermimic.config import ExecutionCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.envs.d0_env import D0Env
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import D0Config, LNActor, actor_observation
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTPolicy, PolicyNormalizer
from instinctlab.utils.instinct_rl_cli import resolve_train_cfg


class DepthExecutionTests(unittest.TestCase):
    def test_temporal_memory_defaults(self):
        task = "Instinct-PGMT-SuperMimicD0Temporal-G1-Newton-v0"
        for architecture, source, frames in (("t1", "ema", 32), ("t4", "online", 52), ("t6", "online", 48)):
            flags = [
                f"agent.depth.architecture={architecture}",
                f"agent.depth.source={source}",
                f"agent.depth.frames={frames}",
            ]
            for profile in ("base", "p1", "p2a", "p2_cluster1_48g", "p2_cluster4_24g"):
                _, cfg = resolve_train_cfg(task, flags + [f"agent.execution_profile={profile}"])
                self.assertEqual(cfg.compact_foot_field, profile.startswith("p2"))
                self.assertEqual(cfg.deduplicate_replay, profile.startswith("p2"))
                self.assertFalse(cfg.single_stream_survival)
            for option in ("agent.store_replay_diagnostics=true", "env.observations.policy.last_action.scale=0.5"):
                _, cfg = resolve_train_cfg(task, flags + [option])
                self.assertFalse(cfg.deduplicate_replay)
        _, control = resolve_train_cfg(task, ["agent.depth.architecture=t6", "agent.depth.frames=48"])
        self.assertFalse(control.deduplicate_replay)

    def test_replay_and_survival_switches_do_not_change_temporal_budgets(self):
        task = "Instinct-PGMT-SuperMimicD0Temporal-G1-Newton-v0"
        for architecture, source, frames in (("t1", "ema", 32), ("t4", "online", 52), ("t6", "online", 48)):
            flags = [
                f"agent.depth.architecture={architecture}",
                f"agent.depth.source={source}",
                f"agent.depth.frames={frames}",
                "agent.compact_foot_field=true",
            ]
            _, baseline = resolve_train_cfg(task, flags + ["agent.execution_profile=base"])
            for profile in ("p2_cluster1_48g", "p2_cluster4_24g"):
                for deduplicate, single in ((False, True), (True, True), (False, False), (True, False)):
                    _, cfg = resolve_train_cfg(
                        task,
                        flags
                        + [
                            f"agent.execution_profile={profile}",
                            f"agent.deduplicate_replay={str(deduplicate).lower()}",
                            f"agent.single_stream_survival={str(single).lower()}",
                        ],
                    )
                    self.assertEqual(cfg.deduplicate_replay, deduplicate)
                    self.assertEqual(cfg.single_stream_survival, single)
                    self.assertEqual(cfg.depth, baseline.depth)
                    self.assertEqual(cfg.supermimic["collection"]["replay_steps"], 500)
                    for name in baseline.supermimic.keys() - {"execution"}:
                        self.assertEqual(cfg.supermimic[name], baseline.supermimic[name])

    def test_temporal_profiles_preserve_data_and_update_budgets(self):
        task = "Instinct-PGMT-SuperMimicD0Temporal-G1-Newton-v0"
        for architecture, source, frames in (("t1", "ema", 32), ("t6", "online", 48), ("t4", "online", 52)):
            overrides = [
                f"agent.depth.architecture={architecture}",
                f"agent.depth.source={source}",
                f"agent.depth.frames={frames}",
                "agent.compact_foot_field=true",
                "agent.single_stream_survival=true",
            ]
            _, base = resolve_train_cfg(task, [*overrides, "agent.execution_profile=base"])
            _, fresh = resolve_train_cfg(task, overrides)
            self.assertEqual(fresh.execution_profile, "p2a")
            self.assertFalse(base.supermimic["execution"]["fused_actor"])
            for profile in ("p1", "p2a", "cluster4_24g", "p2_cluster1_48g", "p2_cluster4_24g"):
                _, cfg = resolve_train_cfg(task, [*overrides, f"agent.execution_profile={profile}"])
                for key in (
                    "depth",
                    "actor_scan_dr",
                    "sampling_recipe",
                    "compact_foot_field",
                    "single_stream_survival",
                ):
                    self.assertEqual(getattr(cfg, key), getattr(base, key))
                for key in base.supermimic.keys() - {"execution"}:
                    self.assertEqual(cfg.supermimic[key], base.supermimic[key], key)
                flags = cfg.supermimic["execution"]
                self.assertTrue(flags["fused_actor"] and flags["shared_critic_buffer"] and flags["share_foot_fk"])
                self.assertFalse(flags["cache_actor_scan"])
                is_p2 = profile == "p2a" or profile.startswith("p2_")
                self.assertEqual(flags["pipeline_starts"], is_p2)
                if is_p2:
                    self.assertEqual(fresh.supermimic, cfg.supermimic)

    def test_joint_variants_keep_their_specialized_updates(self):
        for suffix in ("D0A10", "D0A50", "D0J10LN"):
            task = f"Instinct-PGMT-SuperMimic{suffix}-G1-Newton-v0"
            _, cfg = resolve_train_cfg(task, [])
            flags = cfg.supermimic["execution"]
            if suffix == "D0J10LN":
                self.assertFalse(flags["pipeline_starts"])
            else:
                self.assertFalse(flags["share_foot_fk"] or flags["reuse_wm_weights"] or flags["fused_frozen_wm"])

    def test_fused_policy_preserves_latent_boundary_and_gradients(self):
        torch.manual_seed(41)
        actor = LNActor()
        normalizer = PolicyNormalizer(1865, 187).eval()
        physical = torch.randn(6, 1865, requires_grad=True)
        latent = torch.randn(6, 64, requires_grad=True)
        packed = actor_observation(physical, latent)
        base = PGMTPolicy(actor, normalizer, ExecutionCfg(actor_recompute=False))
        fast = PGMTPolicy(actor, normalizer, ExecutionCfg(fused_actor=True, actor_recompute=False))
        a, b = base(packed), fast(packed)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        params = (physical, latent, *actor.parameters())
        original = torch.autograd.grad(a.sum(), params, allow_unused=True, retain_graph=True)
        actual = torch.autograd.grad(b.sum(), params, allow_unused=True)
        self.assertIsNone(actual[1])
        self.assertFalse(actual[0][:, 1678:].any())
        self.assertGreater(actual[0][:, :930].norm(), 0)
        torch.testing.assert_close(original, actual, atol=0, rtol=0)

    def test_fast_step_advances_camera_once_and_forwards_ankle_clearance(self):
        # Four asynchronous camera phases and a critic-only final step.
        def rollout(fast):
            wm = object.__new__(D0Env)
            wm.visual = SimpleNamespace(cfg=D0Config("C10", chunk=4), encode=lambda x: x)
            wm.renderer = lambda x: x
            wm.groups = wm.camera_groups(torch.tensor([0, 1, 2, 3]))
            wm.ids = torch.arange(4)
            wm.horizon, wm._rollout_step = 7, 0
            wm.visual_path = [torch.zeros(4, 64)]
            wm.xi = wm.history = wm.support = wm.state = torch.zeros(4, 64)
            wm.valid = torch.ones(4, dtype=torch.bool)
            wm.observation = torch.zeros(4, 1865)
            wm.critic_features = torch.empty(4, 8, 64)
            wm.states, wm.actions, wm.previous_actions, wm.supports, wm.logits = [wm.state], [], [], [], []
            wm.contexts = wm.proprio_noise = wm.observation_noise = [{}] * 8
            wm.rep_state = wm.aux_state = wm.last_actions = wm.sim_ctx = wm.previous_action = wm.state
            wm.representation = SimpleNamespace(
                represent=lambda x: x, extract_aux_state=lambda x: x, joint_state=lambda x: x
            )
            wm.step_forward = wm.transition
            wm.mdp = SimpleNamespace(observation_layout={"terrain": slice(1678, None)})
            wm.execution = ExecutionCfg(wm_recompute=False)
            wm.clearance = wm.state if fast else None

            def predict(state, action, *args, recompute, clearance=None):
                self.assertEqual(clearance is not None, fast)
                return (state if clearance is None else clearance) + action, None

            wm.dynamics = SimpleNamespace(
                predict_transition=predict,
                foot_patch=SimpleNamespace(poses=lambda x: (x, None), clearance=lambda x, _: x),
            )
            wm.finish_transition = lambda x, _, hist, support, action, *args, **kwargs: (
                x,
                hist,
                support,
                action,
                x,
                wm.observation,
                wm.valid,
                None,
            )
            action = torch.ones(4, 64, requires_grad=True)
            for _ in range(wm.horizon):
                obs = wm.step_actor(action) if fast else wm.step(action)[0]
                torch.testing.assert_close(obs["actor"][:, 1678:1742], wm.visual_path[-1])
            self.assertEqual(len(wm.visual_path), wm.horizon + 1)
            torch.testing.assert_close(wm.visual_path[-1][:, 0], torch.tensor([5.0, 4.0, 3.0, 2.0]))
            return torch.stack(wm.visual_path), wm.critic_features[:, 1:], torch.autograd.grad(wm.state.sum(), action)

        torch.testing.assert_close(rollout(False), rollout(True), atol=0, rtol=0)
