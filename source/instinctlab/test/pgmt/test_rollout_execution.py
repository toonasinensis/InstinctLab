"""Parity of the Height187 execution paths, independent of a simulator."""

import torch
import unittest
from types import SimpleNamespace

from instinctlab.assets.pgmt_g1 import BODY_NAMES, G1_CYLINDER_CFG, JOINT_NAMES
from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
from instinctlab.tasks.shadowing.pgmt.models.restored_cnn import HeightEncoder
from instinctlab.tasks.shadowing.pgmt.supermimic.actor_scan import ActorScan
from instinctlab.tasks.shadowing.pgmt.supermimic.foot_patch import FootPatch
from instinctlab.tasks.shadowing.pgmt.supermimic.layouts import RobotLayout
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_learner_utils import CapturedUpdate
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_policy_learner import (
    PGMTActorCriticPolicyLearner,
    grouped_quantile,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTDynamics
from instinctlab.tasks.shadowing.pgmt.supermimic.priority_starts import relative
from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_mdp import PGMTMDP
from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_rewards import RobotKinematics


class RolloutExecutionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)

    def test_execution_profiles_leave_training_and_sampling_unchanged(self):
        from instinctlab.utils.instinct_rl_cli import resolve_train_cfg

        task = "Instinct-PGMT-SuperMimic-G1-Newton-v0"
        _, base = resolve_train_cfg(task, ["agent.execution_profile=base"])
        _, fresh = resolve_train_cfg(task, [])
        self.assertEqual(fresh.execution_profile, "p2a")
        for profile in ("p1", "p2a", "cluster1_48g", "cluster4_24g", "p2_cluster1_48g", "p2_cluster4_24g"):
            option = f"agent.execution_profile={profile}"
            env, cfg = resolve_train_cfg(task, [option])
            for key in base.supermimic.keys() - {"execution"}:
                self.assertEqual(cfg.supermimic[key], base.supermimic[key], key)
            for name in ("sampling_recipe", "prioritized_starts", "terrain_return_sampling", "actor_scan_dr"):
                self.assertEqual(getattr(cfg, name), getattr(base, name))
            flags = cfg.supermimic["execution"]
            is_p2 = profile == "p2a" or profile.startswith("p2_")
            self.assertEqual(cfg.execution_profile, "p2a" if is_p2 else "p1")
            if is_p2:
                self.assertEqual(fresh.supermimic, cfg.supermimic)
            self.assertEqual(
                env.scene.motion_reference.motion_buffers["LAFAN"].load_chunk_frames, 65536 if is_p2 else 0
            )
            for flag in (
                "pipeline_starts",
                "skip_terminal_history",
                "cache_spawn",
                "fuse_motion_reads",
                "collect_policy_only",
                "capture_collection_actor",
            ):
                self.assertEqual(flags[flag], is_p2)
            self.assertFalse(flags["overlap_wm_buckets"])
            self.assertFalse(flags["actor_recompute"])
            self.assertTrue(flags["wm_reduce_bf16"])
            self.assertTrue(flags["wm_symmetric_muon"])
            self.assertFalse(flags["wm_recompute"])
            self.assertTrue(flags["fused_body_fk"] and flags["fused_ankles"] and flags["cache_actor_scan"])
            self.assertTrue(flags["actor_bf16"] and flags["critic_bf16"])
            _, override = resolve_train_cfg(task, [option, "agent.supermimic.execution.actor_bf16=false"])
            self.assertFalse(override.supermimic["execution"]["actor_bf16"])
            _, override = resolve_train_cfg(
                task, [option, "agent.supermimic.execution.wm_bf16=false", "agent.actor_scan_dr.enabled=false"]
            )
            execution = override.supermimic["execution"]
            self.assertFalse(execution["reuse_wm_weights"] or execution["fused_frozen_wm"])
            self.assertFalse(execution["wm_reduce_bf16"])
            self.assertFalse(execution["overlap_wm_buckets"])
            self.assertFalse(execution["cache_actor_scan"])
            _, override = resolve_train_cfg(task, [option, "agent.supermimic.execution.actor_recompute=true"])
            self.assertTrue(override.supermimic["execution"]["actor_recompute"])
        self.assertFalse(base.supermimic["execution"]["fused_body_fk"])
        self.assertFalse(base.supermimic["execution"]["wm_symmetric_muon"])
        env, cfg = resolve_train_cfg(
            task,
            [
                "agent.execution_profile=p2_cluster4_24g",
                "env.scene.motion_reference.motion_buffers.LAFAN.load_chunk_frames=1024",
                "agent.supermimic.execution.stream_updates=false",
                "agent.supermimic.execution.cache_spawn=false",
                "agent.supermimic.execution.overlap_wm_buckets=true",
            ],
        )
        self.assertEqual(env.scene.motion_reference.motion_buffers["LAFAN"].load_chunk_frames, 1024)
        self.assertFalse(cfg.supermimic["execution"]["pipeline_starts"])
        self.assertFalse(cfg.supermimic["execution"]["cache_spawn"])
        self.assertTrue(cfg.supermimic["execution"]["overlap_wm_buckets"])
        with self.assertRaisesRegex(ValueError, "execution_profile"):
            resolve_train_cfg(task, ["agent.execution_profile=unknown"])

    def test_overlapping_reference_windows_match_every_individual_frame(self):
        mdp = object.__new__(PGMTMDP)
        mdp.reference_frames = 11
        n, steps, frames = 6, 33, 86
        mdp.reference_q = torch.randn(n, 29)
        mdp.reference_qd = torch.randn(n, 29)
        mdp.command = SimpleNamespace(
            labels=torch.randint(2, (frames, 14)),
            label_valid=torch.rand(frames, 14) > 0.1,
            label_lengths=torch.tensor([50, 1, 35]),
            label_starts=torch.tensor([0, 50, 51]),
        )
        mdp.bank = SimpleNamespace()
        for key, shape in dict(
            base_pos_w=(3,),
            base_quat_w=(4,),
            base_lin_vel_w=(3,),
            joint_pos=(29,),
            joint_vel=(29,),
            link_quat_w=(14, 4),
            link_pos_w=(14, 3),
            link_lin_vel_w=(14, 3),
            link_ang_vel_w=(14, 3),
        ).items():
            data = torch.randn(frames, *shape)
            if "quat" in key:
                data = torch.nn.functional.normalize(data, dim=-1)
            setattr(mdp.bank, key, SimpleNamespace(_concatenated_tensor=data, _batch_starts=mdp.command.label_starts))
        start = dict(
            env_id=torch.tensor([1, 3, 2, 1, 4, 0]),
            motion=torch.tensor([0, 1, 0, 2, 0, 2]),
            frame=torch.tensor([0, 0, 49, -1, 7, 35]),
            placement_position=torch.randn(n, 3),
            placement_rotation=torch.nn.functional.normalize(torch.randn(n, 4), dim=-1),
            level=torch.arange(n),
            family=torch.arange(n) % 4,
        )
        batch = mdp.context(start, steps=steps)
        rank_inputs = mdp.context(start, features_only=True)
        self.assertNotIn("ref_body_position", rank_inputs)
        for name, value in rank_inputs.items():
            torch.testing.assert_close(value, batch[name][0])
        for t in range(steps):
            row = {k: v[t] for k, v in batch.items()}
            row["ref_joints"] = torch.cat((row.pop("window_q"), row.pop("window_qd")), -1)
            torch.testing.assert_close(row, mdp.context(start, t))
        q = batch["window_q"]
        self.assertEqual(q.untyped_storage().nbytes(), n * (steps + 10) * 29 * q.element_size())

    def test_shared_critic_features_exclude_bootstraps_and_do_not_go_stale(self):
        batch, horizon, width = 13, 7, 5
        learner = object.__new__(PGMTActorCriticPolicyLearner)
        learner.cfg = SimpleNamespace(horizon=horizon)
        learner.gradient_data = None
        learner.execution = SimpleNamespace(shared_critic_buffer=True)
        weight = torch.randn(width, requires_grad=True)
        learner.value_forward = lambda x: x @ weight
        buffer = torch.empty(batch, horizon + 1, width)
        for _ in range(2):
            features = torch.randn(batch, horizon, width)
            buffer[:, :-1].copy_(features)
            buffer[:, -1].fill_(float("nan"))
            targets = torch.randn(batch * horizon)
            for ids in torch.randperm(batch * horizon).tensor_split(4):
                loss, stats = learner._critic_objective(buffer.flatten(0, 1), targets, ids, 0)
                expected = (features.flatten(0, 1)[ids] @ weight - targets[ids]).square().mean()
                torch.testing.assert_close(stats["value_loss"], expected)
                torch.testing.assert_close(torch.autograd.grad(loss, weight), torch.autograd.grad(expected, weight))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay")
    def test_replay_casts_read_the_latest_frozen_dynamics(self):
        model = SimpleNamespace(
            execution=SimpleNamespace(bf16=True),
            trunk=torch.nn.Sequential(
                torch.nn.Linear(16, 32),
                torch.nn.LayerNorm(32),
                torch.nn.SiLU(),
                torch.nn.Linear(32, 32),
                torch.nn.LayerNorm(32),
                torch.nn.SiLU(),
            ).cuda(),
        )
        with self.assertRaisesRegex(ValueError, "frozen"):
            PGMTDynamics.prepare_rollout_weights(model)
        model.trunk.requires_grad_(False)
        PGMTDynamics.prepare_rollout_weights(model)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            PGMTDynamics.prepare_rollout_weights(model)
            cached = model.rollout_weights
            model.rollout_weights = None
        for _ in range(2):
            for layer in model.trunk[::3]:
                layer.weight.normal_()
                layer.bias.normal_()
            graph.replay()
            for (weight, bias), layer in zip(cached, model.trunk[::3], strict=True):
                torch.testing.assert_close(weight, layer.weight.bfloat16(), rtol=0, atol=0)
                torch.testing.assert_close(bias, layer.bias.bfloat16(), rtol=0, atol=0)
        self.assertIsNone(model.rollout_weights)

    def test_grouped_quantile_and_start_median(self):
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            cells = torch.randint(0, 44, (4096,), device=device)
            values = torch.randn(len(cells), device=device)
            values[::10] = float("nan")
            values[1::10] = 0
            cells[0] = 45
            cells[1] = 46
            mask = torch.arange(51, device=device)[:, None] == cells[None]
            dense = torch.where(mask, values[None], float("nan"))
            for q in (0.0, 0.5, 0.85, 0.93, 1.0):
                torch.testing.assert_close(
                    grouped_quantile(values, cells, len(dense), q), dense.nanquantile(q, 1), equal_nan=True
                )
            for v in ([0, 0], [0, 1, 0], [1, 2, 4, 0, 8], [1, 2, 3]):
                ema = torch.tensor(v, device=device, dtype=torch.float32)
                expected = torch.where(ema > 0, ema / ema[ema > 0].median().clamp_min(1e-10), 1.0)
                torch.testing.assert_close(relative(ema), expected)

    def test_scan_packing_recovers_when_resumed_replay_fills(self):
        learner = object.__new__(PGMTActorCriticPolicyLearner)
        sensor = object.__new__(ActorScan)
        sensor.period = 5
        learner.wm_env = SimpleNamespace(actor_scan=sensor)
        learner.cache_actor_scan = True
        learner._actor_update = CapturedUpdate(None, None)
        learner._critic_update = CapturedUpdate(None, None)

        def select(ages):
            data = {("scan", "start"): torch.arange(4096) % ages}
            learner._prepare_scan_rows(data)
            return "refresh_rows" in data

        self.assertTrue(select(4))
        for ages, packed in ((6, False), (8, True)):
            for update in (learner._actor_update, learner._critic_update):
                update._inputs = object()
            self.assertEqual(select(ages), packed)
            self.assertTrue(learner.cache_actor_scan)
            for update in (learner._actor_update, learner._critic_update):
                self.assertIsNone(update._inputs)
        learner._actor_update._graph = object()
        self.assertFalse(select(1))
        self.assertFalse(learner.cache_actor_scan)
        self.assertFalse(learner._actor_update.captured)

    def test_held_scan_features_and_gradients(self):
        batch, horizon = 260, 12
        axis = torch.linspace(-3, 3, 121)
        field = HeightField(
            0.5 * axis[None, :] + axis[:, None],
            (-3, -3),
            0.05,
            scan=dict(size=(1.6, 1.0), spacing=0.1, offset=(0.4, 0.0)),
        )
        mdp = SimpleNamespace(
            heightfield=field, state_layout=RobotLayout(29).state, observation_layout={"terrain": slice(2, 189)}
        )
        sensor = ActorScan(mdp, torch.Generator().manual_seed(42), period_steps=5, offset_m=0.05, noise_m=0.03)
        start = torch.arange(batch) * 3 % 47
        inputs = dict(
            start=start,
            offset=torch.rand(batch, 3) * 0.05,
            pose=torch.rand(batch, 4) * 0.2,
            seeds=sensor._seeds(batch, horizon),
        )
        rows, overflow = sensor.refresh_rows(start)
        self.assertFalse(overflow)
        self.assertTrue(sensor.refresh_rows(torch.zeros_like(start))[1])
        self.assertLess(rows.shape[1], batch)
        encode = HeightEncoder()
        states = torch.randn(horizon, batch, 71) * 0.1
        states[:, :, 6] = 1
        states.requires_grad_()
        held, dense, cached = None, [], []
        for t, state in enumerate(states):
            held = sensor.rollout(inputs, state, t, held)
            dense.append(encode(held))
            cached.append(
                encode(held) if t == 0 else sensor.refresh_features(inputs, state, t, rows, cached[-1], encode)
            )
        a, b = torch.stack(dense), torch.stack(cached)
        torch.testing.assert_close(a, b)
        params = (states, *encode.parameters())
        upstream = torch.randn_like(a) * 0.01
        da = torch.autograd.grad(a, params, upstream)
        db = torch.autograd.grad(b, params, upstream)
        torch.testing.assert_close(da, db, atol=4e-6, rtol=2e-4)
        self.assertGreater(db[0].abs().max().item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "Ada CUDA backend")
    def test_symmetric_muon_matches_torch(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Specialized for Ada")
        from torch.optim._muon import _zeropower_via_newtonschulz

        from instinctlab.tasks.shadowing.pgmt.supermimic.learners.symmetric_muon import square_newton_schulz

        options = ((3.4445, -4.7750, 2.0315), 5, 1e-7)
        x = torch.randn(2048, 2048, device="cuda")
        for update in (x, x[:, :128], torch.zeros_like(x), x[:, :16] @ x[:16]):
            expected = _zeropower_via_newtonschulz(update, *options)
            actual = square_newton_schulz(update, *options)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "G1 CUDA backend")
    def test_ankle_and_support_gradients(self):
        import warp as wp

        wp.init()
        legs = RobotKinematics(
            G1_CYLINDER_CFG.spawn.asset_path, JOINT_NAMES, ["left_ankle_roll_link", "right_ankle_roll_link"], "cuda"
        )
        axis = torch.linspace(-3, 3, 601, device="cuda")
        field = HeightField(0.3 * axis[:, None] + 0.25 * axis[None], (-3, -3), 0.01)
        patch = FootPatch(legs, field)
        state = torch.randn(513, 71, device="cuda") * 0.4
        state[:, 3:7] = torch.nn.functional.normalize(state[:, 3:7], dim=-1)
        state[0].zero_()
        state[0, 6] = 1
        state[1, 3:7] *= 1.5
        state.requires_grad_()

        def inputs():
            position, rotation = patch.poses(state)
            return position, rotation, patch.clearance(position, rotation), field.query(position[..., :2])[0]

        ref = inputs()
        patch.enable_fused_poses()
        fused = inputs()
        torch.testing.assert_close(ref, fused, atol=3e-6, rtol=1e-5)
        weights = tuple(torch.randn_like(x) for x in ref)
        a = torch.autograd.grad(ref, state, weights)[0]
        b = torch.autograd.grad(fused, state, weights)[0]
        torch.testing.assert_close(a, b, atol=4e-5, rtol=2e-5)
        self.assertLess(((b - a).norm() / a.norm()).item(), 2e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "BF16 CUDA backend")
    def test_frozen_normalization_preserves_float_head_and_input_vjp(self):
        from torch.nn import functional as F

        from instinctlab.tasks.shadowing.pgmt.supermimic.frozen_dynamics import frozen_norm_silu

        for width in (91, 2048):
            x = torch.randn(155, width, device="cuda", dtype=torch.bfloat16)
            x[0] = 0
            x.requires_grad_()
            w = torch.randn(width, device="cuda")
            b = torch.randn_like(w)
            ref = F.silu(F.layer_norm(x.float(), (width,), w, b, eps=1e-5))
            y = frozen_norm_silu(x, w, b, 1e-5, True)
            torch.testing.assert_close(y, ref, atol=3e-6, rtol=1e-5)
            self.assertEqual(frozen_norm_silu(x, w, b, 1e-5, False).dtype, x.dtype)
            v = torch.randn_like(ref)
            dr = torch.autograd.grad(ref, x, v)[0].float()
            dy = torch.autograd.grad(y, x, v)[0].float()
            self.assertLess(((dy - dr).norm() / dr.norm()).item(), 1e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "G1 CUDA backend")
    def test_g1_body_forward_and_vjp(self):
        import warp as wp

        from instinctlab.tasks.shadowing.pgmt.supermimic.utils.g1_body_fk import G1BodyKinematics

        wp.init()
        fk = RobotKinematics(G1_CYLINDER_CFG.spawn.asset_path, JOINT_NAMES, BODY_NAMES, "cuda")
        rewards = SimpleNamespace(
            kinematics=fk,
            root_com=torch.randn(23, 3, device="cuda") * 0.1,
            body_com=torch.randn(23, len(BODY_NAMES), 3, device="cuda") * 0.1,
        )
        fused = G1BodyKinematics(rewards)
        state = torch.randn(509, 71, device="cuda")
        state[:, 3:7] = torch.nn.functional.normalize(state[:, 3:7], dim=-1)
        state[0].zero_()
        state[0, 6] = 1
        state[1, 3:7] *= 0.85
        state.requires_grad_()
        ids = torch.randint(23, (len(state),), device="cuda")
        a = fk.forward(state, rewards.root_com[ids], rewards.body_com[ids])
        b = fused(state, ids)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=6e-6)
        weights = tuple(torch.randn_like(x) for x in a)
        da = torch.autograd.grad(a, state, weights)[0]
        db = torch.autograd.grad(b, state, weights)[0]
        torch.testing.assert_close(da, db, atol=6e-5, rtol=2e-5)
        self.assertLess(((db - da).norm() / da.norm()).item(), 2e-6)
