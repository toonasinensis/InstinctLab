"""D0 invariants. Run with unittest on CPU, without simulator assets."""

import copy
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import unittest
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.config.g1 import pgmt_supermimic_cfg as recipes
from instinctlab.tasks.shadowing.pgmt.supermimic.envs.d0_env import D0Env
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.d0_joint import advance, enable_joint, joint, latent_mask
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import (
    D0Actor,
    D0Config,
    DepthInput,
    FrameReplay,
    VisualLearner,
    actor_observation,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0_inference import D0Inference
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.pgmt_perception import PGMTDepthEncoder
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTPolicy, PolicyNormalizer


class Flat:
    def query(self, xy):
        return torch.zeros_like(xy[:, 0]), xy[:, 0].isfinite()

    def local(self, position, yaw):
        return -position[:, 2:3].expand(-1, 187), torch.ones_like(yaw, dtype=torch.bool)


def _two_rank(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, world_size=2, rank=rank)
    try:
        torch.manual_seed(101 + rank)
        cfg = D0Config("B10", frames=1, batch=4, updates=2)
        frames = FrameReplay(2, cfg, "cpu")
        ids = torch.arange(2)
        frames.insert(ids, torch.full((2, 32, 48), 1000 * rank, dtype=torch.int16), torch.zeros(2, 71), Flat())
        learner = VisualLearner(cfg, "cpu")
        learner.update(frames, ids, torch.Generator().manual_seed(rank))
        assert learner.version == 1
        norm = D0Actor().height_encoder
        sums = torch.zeros(129)
        if rank:
            sums[:64], sums[64:128], sums[-1] = 6, 20, 2
        norm.update(sums)
        torch.testing.assert_close(norm.mean, torch.full((64,), 3.0))
        torch.testing.assert_close(norm.std, torch.ones(64))
        wm = object.__new__(D0Env)
        wm.visual = SimpleNamespace(cfg=D0Config("C10", chunk=2))
        groups, _ = wm.camera_groups(torch.tensor([0, 0, 0, 1]) if rank else torch.arange(4))
        assert wm.graph_overflow and groups.shape == (5, 3)
        for module in (learner.online, learner.target, learner.predictor):
            for p in module.parameters():
                reference = p.detach().clone()
                dist.broadcast(reference, 0)
                torch.testing.assert_close(p, reference, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class D0Tests(unittest.TestCase):
    def test_ddp_empty_rank(self):
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(_two_rank, args=(root + "/init",), nprocs=2)

    def setUp(self):
        torch.manual_seed(42)

    def test_six_recipes(self):
        base = recipes.Height187SamplingCfg().to_dict()
        for variant in ("A10", "B10", "C10", "A50", "B50"):
            cfg = getattr(recipes, f"D0{variant}Cfg")().to_dict()
            self.assertEqual(cfg["depth"]["variant"], variant)
            self.assertFalse(cfg["actor_scan_dr"]["enabled"])
            for key in base.keys() - {"supermimic", "runner_class_name", "actor_scan_dr", "policy"}:
                self.assertEqual(base[key], cfg[key], key)
            for key, value in base["supermimic"].items():
                self.assertEqual(value, cfg["supermimic"][key])
            self.assertEqual(cfg["depth"]["frames"], 32)
        self.assertTrue(base["actor_scan_dr"]["enabled"])

    def test_full_only_removes_age_filter(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.learners.d0_joint import recent_targets

        old = recipes.D0A10Cfg().to_dict()["depth"]
        full = recipes.D0A10FullCfg().to_dict()["depth"]
        self.assertEqual(full, dict(old, max_latent_age=None))
        start = torch.tensor([[0], [150]])
        end = torch.tensor([[1, 2, 3], [151, 152, 153]])
        self.assertEqual(recent_targets(start, end, 200, old["max_latent_age"]).sum().item(), 3)
        use = recent_targets(start, end, 200, full["max_latent_age"])
        valid = torch.tensor([[True, True, True], [True, False, True]])
        data = dict(image_valid=torch.ones_like(valid), next_image_valid=valid, fresh=torch.tensor(
            [[False, True, True], [True, True, True]]))
        causal = torch.tensor([[1, 1, 0], [1, 1, 1]])
        torch.testing.assert_close(latent_mask(data, causal) * use, torch.tensor([[0, 1, 0], [1, 0, 0]]))

    def test_z16_and_invalid(self):
        p = DepthInput()
        raw = torch.tensor([0, 1, 1000, 2500, 65535], dtype=torch.uint16)[:, None, None].expand(-1, 32, 48)
        torch.testing.assert_close(p(raw)[:, 0, 10, 10], torch.tensor([0.5, -0.4996, -0.1, 0.5, 0.5]))
        torch.testing.assert_close(p(raw, 0.0005)[2], p(torch.full((1, 32, 48), 500))[0])

    def test_sensor_crop_and_legacy(self):
        raw = torch.randint(0, 3000, (3, 36, 64)).to(torch.uint16)
        pre = DepthInput()
        torch.testing.assert_close(pre(raw), pre(raw[:, 2:-2, 8:-8]), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            pre(torch.ones(3, 48, 64))
        self.assertEqual(DepthInput(legacy=True)(torch.ones(3, 48, 64)).shape[-2:], (48, 64))
        self.assertFalse(D0Actor(legacy=True).height_encoder.state_dict())

    def test_normalization_round_trip(self):
        norm = D0Actor().height_encoder
        norm.update(torch.zeros(129))
        self.assertFalse(norm.initialized)
        x = torch.randn(64, 64, requires_grad=True)
        norm.update(torch.cat((x.detach().sum(0), x.detach().square().sum(0), torch.tensor([64.0]))))
        torch.testing.assert_close(norm(x), (x - x.mean(0)) / x.std(0, unbiased=False))
        self.assertFalse(norm(x).requires_grad)
        other = D0Actor().height_encoder
        other.load_state_dict(norm.state_dict())
        torch.testing.assert_close(other(x), norm(x), atol=0, rtol=0)

    def test_padded_camera_groups(self):
        wm = object.__new__(D0Env)
        wm.visual = SimpleNamespace(cfg=D0Config("C10", chunk=3), encode=lambda x: x)
        wm.renderer = lambda x: x
        wm.horizon = 32
        phase = torch.tensor([4, 1, 2, 4, 0, 0, 4])
        wm.groups = wm.camera_groups(phase)
        self.assertFalse(wm.graph_overflow)
        wm.visual_path = [torch.zeros(len(phase), 64)]
        for i in range(1, 11):
            state = torch.full_like(wm.visual_path[-1], float(i))
            z = wm.external_latent(state, i)
            torch.testing.assert_close(z, torch.where(((phase + i) % 5 == 0)[:, None], state, wm.visual_path[-1]))
            wm.visual_path.append(z)

    def test_compact_field(self):
        from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
        from instinctlab.tasks.shadowing.pgmt.supermimic.foot_patch import CompactFootField

        source = HeightField(torch.rand(8, 11) * 12 - 6, (0.0, 0.0), 0.01)
        compact = CompactFootField(source)
        xy = torch.rand(4, 70, 2) * 0.13 - 0.01
        a, va = source.query(xy)
        b, vb = compact.query(xy)
        torch.testing.assert_close(va, vb)
        torch.testing.assert_close(a, b, atol=0.000126, rtol=0)
        source.heights.fill_(9)
        with self.assertRaises(ValueError):
            CompactFootField(source)

    def test_exact_d0_pool(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.perception.pgmt_perception import D0Pool

        x = torch.randn(4, 32, 8, 12, requires_grad=True)
        expected = torch.nn.functional.adaptive_avg_pool2d(x, (6, 8))
        got = D0Pool()(x)
        torch.testing.assert_close(got, expected)
        upstream = torch.randn_like(got)
        torch.testing.assert_close(*[torch.autograd.grad(out, x, upstream)[0] for out in (got, expected)])

    def test_bridge_and_legacy(self):
        model = PGMTDepthEncoder()
        old = PGMTDepthEncoder(legacy_linear=True)
        old.load_state_dict(model.state_dict())
        x = torch.randn(3, 1, 32, 48)
        torch.testing.assert_close(old(x), model.projection(model.depth(x)))
        torch.testing.assert_close(model(x), model.projection(torch.nn.functional.elu(model.depth(x))))
        self.assertFalse(torch.equal(old(x), model(x)))

    def test_actor_boundary_and_inference(self):
        a = D0Actor()
        x = torch.randn(4, 1865, requires_grad=True)
        z = torch.randn(4, 64, requires_grad=True)
        packed = actor_observation(x, z)
        action = a(packed)
        b = x.detach().clone()
        b[:, 1678:] = float("nan")
        torch.testing.assert_close(a(actor_observation(b, z)), action)
        action.sum().backward()
        self.assertIsNone(z.grad)
        self.assertGreater(x.grad[:, :930].norm().item(), 0)
        self.assertEqual(x.grad[:, 1678:].norm().item(), 0)
        policy = PGMTPolicy(a, PolicyNormalizer(1865, 187).eval(), recipes.ExecutionCfg())
        live = D0Inference(policy, PGMTDepthEncoder(), D0Config("B10"))
        torch.testing.assert_close(live.act(x[:, :1678], z), policy.collect(packed))
        with self.assertRaises(ValueError):
            live.collect(x)

    def test_held_gradient_and_clock(self):
        for phase in range(5):
            z, age = torch.zeros(1, 64), torch.tensor([[phase]])
            deltas = [torch.ones_like(z, requires_grad=True) for _ in range(32)]
            for delta in deltas:
                z, age = advance(z, age, delta, 5)
            self.assertEqual(z[0, 0].item(), (phase + 32) // 5)
            z.sum().backward()
            for step, delta in enumerate(deltas):
                self.assertEqual(delta.grad[0, 0].item(), float((phase + step + 1) % 5 == 0))

    def test_joint_compiled_recompute_and_indirect_gradient(self):
        from torch.utils.checkpoint import checkpoint

        from instinctlab.tasks.shadowing.pgmt.supermimic.config import DynamicsCfg, ExecutionCfg, RepresentationCfg
        from instinctlab.tasks.shadowing.pgmt.supermimic.layouts import RobotLayout
        from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTDynamics
        from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_representation import REPRESENTATIONS

        rep = REPRESENTATIONS["velocity"](RobotLayout(29), RepresentationCfg(), 0.02, 4, torch.zeros(3))
        cfg = DynamicsCfg(hidden_width=32, hidden_layers=2, terrain_widths=(8,))
        model = PGMTDynamics(rep, Flat(), cfg, 2, (0, 1), 187, ExecutionCfg())
        enable_joint(model, D0Config("A10"))
        model.requires_grad_(False)
        model.delta_head.weight.normal_(std=0.01)
        model.z_head.weight.normal_(std=0.01)
        s = torch.zeros(2, 71)
        s[:, 6] = 1
        a = torch.randn(2, 29, requires_grad=True)
        h = torch.zeros(2, 187)
        context = torch.zeros(2, 2)
        z = torch.randn(2, 64)
        age = torch.full((2, 1), 4.0)

        def rollout(a, recompute, detach):
            args = (model, s, a, a * 0, h, context, z, age)
            if recompute:
                x, _, new, phase = checkpoint(
                    joint, *args, use_reentrant=False, preserve_rng_state=False, early_stop=False
                )
            else:
                x, _, new, phase = joint(*args)
            second = joint(model, x, a * 0, a, h, context, new.detach() if detach else new, phase)
            return second[0].sum()

        def grad(fn, recompute, detach):
            return torch.autograd.grad(fn(a, recompute, detach), a)[0]

        reference = grad(rollout, False, False)
        self.assertGreater((grad(rollout, False, True) - reference).norm().item(), 0)
        compiled = torch.compile(rollout, backend="eager", fullgraph=True)
        torch.testing.assert_close(grad(compiled, True, False), reference)

    def test_c10_uneven_phase_and_bootstrap(self):
        cfg = D0Config("C10", chunk=2)
        wm = object.__new__(D0Env)
        wm.visual = SimpleNamespace(cfg=cfg, encode=lambda x: x)
        wm.renderer = lambda x: x
        wm.groups = wm.camera_groups(torch.tensor([0, 0, 0, 4]))
        self.assertTrue(wm.graph_overflow)
        wm.horizon = 32
        wm.visual_path = [torch.zeros(4, 64)]
        for step in range(1, 33):
            wm.visual_path.append(wm.external_latent(torch.full((4, 64), float(step)), step))
        torch.testing.assert_close(wm.visual_path[-1][:, 0], torch.tensor([30.0, 30.0, 30.0, 31.0]))

    def test_version_cutoff(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.learners.d0_joint import recent_targets

        start = torch.tensor([[[19, 20, 21], [20, 21, 22]]])
        nxt = start + 1
        recent = recent_targets(start, nxt, current=120, limit=100)
        torch.testing.assert_close(recent, torch.tensor([[[False] * 3, [True] * 3]]))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_visual_graph_parity(self):
        device = torch.device("cuda", torch.cuda.current_device())
        cfg = D0Config("B10", frames=2, batch=64, updates=5)
        replay = FrameReplay(64, cfg, device)
        ids = torch.arange(64, device=device)
        for _ in range(2):
            replay.insert(
                ids,
                torch.randint(1, 2501, (64, 32, 48), device=device, dtype=torch.int16),
                torch.rand(64, 71, device=device),
                Flat(),
            )
        eager, graph = VisualLearner(cfg, device), VisualLearner(cfg, device, capture=True)
        graph.load_state_dict(copy.deepcopy(eager.state_dict()))
        rng = [torch.Generator(device=device).manual_seed(12) for _ in range(2)]
        for _ in range(3):
            a, b = (learner.update(replay, ids, g) for learner, g in zip((eager, graph), rng, strict=True))
            self.assertEqual(b["Depth/visual_graph"], 1)
            torch.testing.assert_close(a["Depth/height_mse"], b["Depth/height_mse"])
        for key in ("online", "target", "predictor"):
            torch.testing.assert_close(getattr(eager, key).state_dict(), getattr(graph, key).state_dict())
        graph.load_state_dict(eager.state_dict())
        self.assertFalse(graph.captured_step.captured)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_repeated_graph_retirement(self):
        from tensordict import TensorDict

        from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_learner_utils import CapturedUpdate
        from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_runner import PGMTSuperMimicRunner

        state = torch.ones(16, device="cuda")
        inputs = TensorDict({"x": state.clone()}, batch_size=[])
        steps = [CapturedUpdate(lambda d: {"y": d["x"] + state}, lambda: [state], warmup=1) for _ in range(3)]
        runner = SimpleNamespace(
            policy_learner=SimpleNamespace(_actor_update=steps[1], _critic_update=steps[2]),
            world_model_learner=SimpleNamespace(_captured_update=steps[0]),
        )
        for cycle in range(3):
            for i in range(3):
                inputs["x"].fill_(i + cycle)
                for step in steps:
                    y = step(inputs)["y"]
                    torch.testing.assert_close(y, state + i + cycle)
            assert all(step.captured for step in steps)
            PGMTSuperMimicRunner._reset_update_graphs(runner)
            assert all(not step.captured for step in steps)
            assert len({step.pool_override for step in steps}) == 1

    def test_terminal_and_invalid_supervision(self):
        data = dict(
            image_valid=torch.ones(2, 4, dtype=torch.bool),
            next_image_valid=torch.tensor([[True] * 4, [True, False, True, True]]),
            fresh=torch.tensor([[False, True, False, True]] * 2),
        )
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        torch.testing.assert_close(latent_mask(data, mask), torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))

    def test_frame_ring_wrap_and_ema_resume(self):
        cfg = D0Config("B10", frames=2, batch=8, updates=1)
        frames = FrameReplay(2, cfg, "cpu")
        rng = torch.Generator().manual_seed(42)
        state = torch.zeros(2, 71)
        state[:, 2] = 0.75
        image = torch.full((2, 32, 48), 1000, dtype=torch.int16)
        ids = torch.arange(2)
        frames.insert(ids, image, state, Flat())
        for i in (1, 2):
            frames.insert(ids[:1], image[:1] + i, state[:1], Flat())
        raw, h, mask, _ = frames.sample(ids.repeat(32), rng)
        self.assertTrue((raw[::2] > 1000).all() and (raw[1::2] == 1000).all())
        self.assertTrue((h == 0.25).all() and mask.all())
        visual = VisualLearner(cfg, "cpu")
        optimizers = visual.optimizer.optimizers
        muon = optimizers[0].param_groups[0]["params"]
        self.assertTrue(any(p is visual.online.encoder.projection[0].weight for p in muon))
        self.assertEqual(len(muon), 3)
        initial = visual.encode(raw[:1])
        visual.update(frames, ids, rng)
        self.assertFalse(torch.equal(initial, visual.encode(raw[:1])))
        saved = copy.deepcopy(visual.state_dict())
        other = VisualLearner(cfg, "cpu")
        other.load_state_dict(saved)
        torch.testing.assert_close(visual.encode(raw), other.encode(raw))
        state = rng.get_state()
        visual.update(frames, ids, rng)
        other.update(frames, ids, rng.set_state(state))
        torch.testing.assert_close(visual.encode(raw), other.encode(raw))
        frames.mask.zero_()
        self.assertEqual(other.update(frames, ids, rng)["Depth/updates"], 0)
        self.assertEqual(other.version, 2)

    def test_window_terminal_and_reset_share_tick_but_never_episode(self):
        frames = FrameReplay(2, D0Config("A10", frames=3), "cpu")
        state, ids = torch.zeros(2, 71), torch.arange(2)
        for t in (0, 5, 10, 15):
            raw = torch.full((2, 32, 48), 1000 + t, dtype=torch.int16)
            frames.insert(ids, raw, state, Flat(), tick=t, reset=t == 0)
        frames.insert(ids[:1], raw[:1] + 1, state[:1], Flat(), tick=15, reset=True)
        image, ticks, valid = frames.window(ids, 3)
        self.assertEqual(ticks.tolist(), [[-1, -1, 15], [5, 10, 15]])
        self.assertEqual(image[:, :, 0, 0].tolist(), [[0, 0, 1016], [1005, 1010, 1015]])
        self.assertEqual(valid.sum().item(), 4)
