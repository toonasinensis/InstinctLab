"""Causal temporal replay and the 10 Hz live/imagined/deployed contract."""

import torch
from dataclasses import asdict
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.supermimic.envs.temporal_env import TemporalEnv
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0_inference import D0Inference
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal import TemporalModel
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_learner import TemporalLearner, TemporalReplay
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_live import (
    FeatureJournal,
    TemporalConfig,
    TemporalInference,
    advance,
    empty_memory,
)


def test_journal():
    j = FeatureJournal(8, 2, "cpu")
    ids = torch.arange(2)
    for t in range(1, 60):
        j.write(ids, torch.full_like(ids, t), torch.full((2, 97), t, dtype=torch.half))
    row = j.read(ids, torch.tensor([52, 59]), torch.tensor([100, 4]))
    assert row[0, :, 0].tolist() == list(range(33, 53))
    assert row[1, -1, 0] == 59 and not row[1, :-1].any()


class Terrain:
    def local(self, xyz, yaw):
        return xyz[:, :1].expand(-1, 187), torch.ones(len(xyz), device=xyz.device, dtype=torch.bool)


def build(cfg, device):
    replay = TemporalReplay(4, cfg, device)
    ids = torch.arange(4, device=device)
    state = torch.zeros(4, 42, device=device)
    state[:, 6] = 1.0
    for t in range(55):
        raw = torch.full((4, 32, 48), 1000 + t, device=device, dtype=torch.int16)
        prop = torch.randn(4, 5, 93, device=device)
        replay.insert_exposure(ids, raw, state, Terrain(), t, prop, (ids == 0) | (t == 0))
    return replay, ids


def test_replay():
    cfg = TemporalConfig("C10LN", architecture="t4", batch=16, updates=1)
    replay, ids = build(cfg, "cpu")
    raw, _, valid, _ = replay.sequence(ids, torch.tensor([0, 24, 0, 0]), 28)
    assert valid[0].sum() == 1 and raw[0, -1, 0, 0] == 1054 and not raw[0, :-1].any()
    assert raw[1, 0, 0, 0] == 1003 and valid[1].all()
    replay.mask.zero_()
    learner = TemporalLearner(cfg, "cpu")
    assert learner.update(replay, ids, torch.Generator())["Depth/updates"] == 0 and learner.version == 0


@torch.no_grad()
def test_paths():
    torch.manual_seed(42)
    n = 3
    cases = [(mode, "v2") for mode in ("t0", "t1", "tmin", "tpose", "t4", "t6")]
    for mode, depth_mode in cases + [("t1", "near"), ("t6", "near")]:
        cfg = TemporalConfig("C10LN", architecture=mode, depth_mode=depth_mode)
        encoder = TemporalModel(mode, depth_mode=depth_mode).encoder.eval()
        live = TemporalInference(torch.nn.Identity(), encoder, cfg)
        memory = empty_memory(cfg, n, "cpu")
        z = torch.zeros(n, 64, dtype=torch.half)
        history = torch.randn(n, 10, 93)
        obs = torch.cat([x.flatten(1) for x in history.split((3, 3, 29, 29, 29), -1)], -1)
        env = SimpleNamespace(
            visual=SimpleNamespace(cfg=cfg, active=encoder),
            horizon=32,
            groups=(torch.arange(n).expand(5, n), torch.ones(5, n, dtype=torch.bool)),
            memory=memory.clone(),
        )
        for t in range(22):
            raw = torch.randint(50, 2000, (n, 32, 48), dtype=torch.int16)
            if depth_mode == "near":
                raw[1, :5] = 0
                raw[2] = 2500
            if t == 5:
                raw[0] = 0
            if t == 12:
                live.reset([1])
                memory[1] = 0
                z[1] = 0
                env.memory[1] = 0
            env.visual_path = [z.float()]
            env.renderer = lambda state: raw
            result = TemporalEnv.external_latent(env, torch.randn(n, 42, requires_grad=True), 1, history)
            z, memory = advance(cfg, encoder, raw, history[:, -5:], memory, z)
            deployed = live.expose(raw, obs)
            assert torch.equal(deployed, z.float()) and torch.equal(result, deployed)
            assert torch.equal(live.memory, memory) and torch.equal(env.memory, memory)
            assert not result.requires_grad
        live.reset()
        assert not live.held.any() and not live.memory.any()


def check_updates(device="cpu", capture=False):
    for mode in ("t0", "t1", "tmin", "tpose", "t4", "t6"):
        cfg = TemporalConfig("C10LN", architecture=mode, batch=32, updates=6)
        learner = TemporalLearner(cfg, device, capture=capture)
        replay, ids = build(cfg, device)
        rng = torch.Generator(device=device).manual_seed(17)
        stats = learner.update(replay, ids, rng)
        assert stats["Depth/grad"] > 0 and stats["Depth/visual_graph"] == float(capture)
        saved = learner.state_dict()
        old = TemporalLearner(cfg, device)
        old.load_state_dict(saved)
        assert old.version == 1
        checkpoint = dict(
            supermimic=dict(contract=dict(depth_schema="temporal-e0-ln-v2", depth=asdict(cfg))),
            depth=saved,
        )
        for weights in ("ema", "online"):
            policy = D0Inference.from_checkpoint(torch.nn.Identity(), checkpoint, device, encoder_weights=weights)
            expected = old.target if weights == "ema" else old.online.encoder
            assert all(
                torch.equal(a, b) for a, b in zip(policy.encoder.parameters(), expected.parameters(), strict=True)
            )
        print(
            mode,
            float(stats["Depth/height_mse"]),
            float(stats["Depth/grad"]),
            flush=True,
        )
        learner.reset_graph()


def test_updates():
    check_updates()


@torch.inference_mode()
def test_collection_clock():
    """Actual runner and inference, phase spill, mixed reset and every-step alignment."""
    from instinctlab.tasks.shadowing.pgmt.supermimic.runners.temporal_runner import TemporalProbes, TemporalRunner

    n = 5
    ids = torch.arange(n)
    torch.manual_seed(123)
    for mode in ("t1", "t4", "t6"):
        cfg = TemporalConfig("C10LN", architecture=mode, chunk=2)
        enc = TemporalModel(mode).encoder.eval()
        visual = SimpleNamespace(active=enc, version=0, cfg=cfg)

        def render(pose):
            return pose[:, 0, None, None].short().expand(-1, 32, 48)

        runner = SimpleNamespace(
            depth=cfg,
            ids=ids,
            exposed=torch.zeros(n, dtype=torch.bool),
            visual=visual,
            terrain=Terrain(),
            renderer=render,
            memory=empty_memory(cfg, n, "cpu"),
            z_sums=torch.zeros(129),
            held=torch.zeros(n, 64, dtype=torch.half),
            valid=torch.zeros(n, dtype=torch.bool),
            version=torch.zeros(n, dtype=torch.int32),
            frames=TemporalReplay(n, cfg, "cpu"),
            probes=TemporalProbes(10, 2, "cpu", cfg.prefix),
            wm_env=SimpleNamespace(journal=FeatureJournal(40, n, "cpu")),
        )
        m = SimpleNamespace(
            robot_anchor_pos_w=torch.zeros(n, 3),
            robot_anchor_quat_w=torch.zeros(n, 4),
            robot_joint_pos=torch.zeros(n, 29),
        )
        native = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: m))
        live = TemporalInference(SimpleNamespace(collect=lambda obs: obs), enc, cfg, native, render)
        step = torch.zeros(n, dtype=torch.long)
        env = SimpleNamespace(visual=visual, horizon=32, memory=runner.memory.clone())
        env.groups = TemporalEnv.camera_groups(env, step)
        assert env.graph_overflow and env.max_phase_batch == n
        for i in range(115):
            if i == 6:
                step[1:3] = 0
            if i == 9:
                step[3] = 0
            state = torch.zeros(n, 42)
            state[:, 6] = 1
            state[:, 0] = ids + 700 + i
            m.robot_anchor_pos_w = state[:, :3]
            m.robot_anchor_quat_w = state[:, 3:7]
            native.episode_length_buf = step
            hist = torch.randn(n, 10, 93)
            obs = torch.cat([v.flatten(1) for v in hist.split((3, 3, 29, 29, 29), -1)] + [torch.zeros(n, 748)], -1)
            runner.collection_steps = i
            runner.observation = obs
            rec = {"episode_step": step, "history": hist}
            before = runner.held.clone()
            gathered = TemporalRunner.collection_actor_input(runner, state, rec)
            if i:
                env.groups = TemporalEnv.camera_groups(env, step - 1)
                env.renderer = render
                env.visual_path = [before.float()]
                env.memory[step == 0] = 0
                imagined = TemporalEnv.external_latent(env, state, 1, hist)
                # Padded phase groups change GEMM batch shape. Allow fp16 rounding.
                torch.testing.assert_close(imagined, runner.held.float(), atol=0.002, rtol=0.001)
                torch.testing.assert_close(env.memory, runner.memory, atol=0.001, rtol=0.001)
            else:
                env.memory = runner.memory.clone()
            assert torch.equal(live.collect(obs), gathered)
            assert torch.equal(live.memory, runner.memory)
            if mode == "t4":
                assert torch.equal(runner.wm_env.journal.read(ids, rec["frame_count"], step), runner.memory)
            if mode == "t6":
                assert torch.equal(rec["z"], runner.memory)
            step += 1


def test_packed_reset():
    """All 8 labels survive, but earlier episodes cannot alter a later output or its gradient."""
    for mode in ("t4", "t6"):
        cfg = TemporalConfig("C10LN", architecture=mode)
        replay, ids = build(cfg, "cpu")
        batch = replay.sample(ids, torch.Generator())
        assert batch["mask"].all()
        enc = TemporalModel(mode).encoder
        n = cfg.prefix
        raw, prop, valid, episode = (batch[k].clone() for k in ("image", "prop", "valid", "episode"))
        episode[:, : n + 3] = 10
        episode[:, n + 3 :] = 11
        prop = prop.float().requires_grad_()
        first = enc(raw, prop, valid, episode)
        first[:, 3:, 0].sum().backward()
        assert not prop.grad[:, : n + 3].any() and prop.grad[:, n + 3 :].abs().sum() > 0
        with torch.no_grad():
            raw[:, : n + 3] = 13
            prop[:, : n + 3] = 7
            second = enc(raw, prop, valid, episode)
            torch.testing.assert_close(first[:, 3:], second[:, 3:], atol=0, rtol=0)


@torch.no_grad()
def test_exposure_blur_padding():
    """Real groups may be partial. Only the independent blur may see extra images."""
    torch.manual_seed(42)
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        for mode in ("t0", "t1", "t4", "t6"):
            cfg = TemporalConfig("C10LN", architecture=mode, chunk=16)
            enc = TemporalModel(mode).encoder.to(device).eval()
            for n in (1, 13, 16):
                raw = torch.randint(0, 2501, (n, 32, 48), dtype=torch.int16, device=device)
                raw[-1].zero_()
                prop = torch.randn(n, 5, 93, device=device)
                old = torch.randn_like(empty_memory(cfg, n, device))
                held = torch.randn(n, 64, device=device).half()
                args = cfg, enc, raw, prop, old, held
                expected = advance(*args)
                shapes = []
                hook = enc.pre.register_forward_pre_hook(lambda _, x: shapes.append(len(x[0])))
                actual = advance(*args, blur_batch=cfg.chunk)
                hook.remove()
                assert shapes == [cfg.chunk]
                for a, b in zip(actual, expected, strict=True):
                    assert torch.equal(a, b)
