"""HOI forward and replay regression tests. No simulator or optimization required."""

import torch
from copy import deepcopy
from types import SimpleNamespace

import pytest
import warp as wp

from instinctlab.tasks.shadowing.pgmt.supermimic.envs.temporal_env import TemporalEnv
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import DepthInput
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0_camera import _camera
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.hoi_curriculum import AdaptiveMask
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.hoi_depth import HOIDepth
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal import TemporalModel
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_learner import TemporalReplay
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_live import TemporalConfig
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.temporal_runner import TemporalRunner


def episodes(n):
    ids = torch.arange(n, dtype=torch.int32)
    return torch.stack((ids % 4096, ids // 4096 * 317 + 125112, torch.full_like(ids, 2000)), 1)


def test_profiles_and_dynamic_ramp():
    ep = episodes(32768)
    frame = torch.arange(len(ep), dtype=torch.int32) % 47
    for mode, target in (("r0-n", 0), ("r1-lite", 0.2), ("r1", 0.4)):
        aug = HOIDepth(mode, 42, 0, "cpu")
        p, keys = aug.parameters(ep, frame)
        assert abs((p[:, 11] > 0).float().mean() - 0.8) < 0.015
        assert abs((p[:, 15] > 0).float().mean() - target) < 0.015
        assert (p[:, :3].abs() <= 0.02).all() and (p[:, 6:8].abs() <= 0.05).all()
        assert (p[:, 8].abs() <= 0.63).all() and (p[:, 9].abs() <= 0.35).all()
        assert abs(((p[:, 11] == 0) & (p[:, 15] > 0)).float().mean() - target * 0.2) < 0.01
        if mode == "r0-n":
            nominal = p[:, :13]
        assert torch.equal(nominal, p[:, :13])
        half = ep.clone()
        half[:, 2] = 1000
        mid, _ = aug.parameters(half, frame)
        torch.testing.assert_close(mid[:, :13], p[:, :13] * 0.5)
        assert abs((mid[:, 15] > 0).float().mean() - target / 2) < 0.015
        half[:, 2] = 0
        assert not aug.parameters(half, frame)[0].any()
    a = p[p[:, 15] > 0]
    assert (a[:, 15] >= 77).all() and (a[:, 15] <= 691).all()
    sizes = torch.bucketize(a[:, 15].contiguous(), torch.tensor([230.0, 460.0]))
    assert ((torch.bincount(sizes) / len(a) - torch.tensor([0.3, 0.4, 0.3])).abs() < 0.02).all()
    assert ((torch.bincount(a[:, 17].long())[1:] / len(a) - torch.tensor([0.2, 0.4, 0.4])).abs() < 0.02).all()
    assert abs((a[:, 16] == 100).float().mean() - 0.25) < 0.02
    later, other_keys = aug.parameters(ep, frame + 80)
    assert torch.equal(later[:, :13], p[:, :13]) and not torch.equal(keys, other_keys)
    whole = p[:, 17] == 3
    assert torch.equal(p[whole][:, [13, 15, 16]], later[whole][:, [13, 15, 16]])
    ranks = [HOIDepth("r1", 42, rank, "cpu").parameters(ep[:16], frame[:16])[1] for rank in range(4)]
    assert torch.cat(ranks).unique().numel() == 64


def test_mask_pixel_count_and_reordering():
    aug = HOIDepth("r1", 42, 1, "cpu")
    ep = episodes(256)
    frame = torch.arange(len(ep), dtype=torch.int32)

    def render(z, calibration):
        return z.clone()

    raw = torch.full((len(ep), 32, 48), 1700, dtype=torch.int16)
    out, p, mask = aug.render(render, raw, ep, frame)
    assert torch.equal(mask.sum((1, 2)), p[:, 15].long())
    # On this fixed 1.7 m plane, ordinary Gaussian noise must not inject near/far outliers.
    assert not p[:, 12].any()
    assert ((out[~mask] > 100) & (out[~mask] < 2500)).all()
    clean = p[:, 11] == 0
    assert torch.equal((out != raw)[clean], mask[clean])
    assert mask[clean].any()
    idx = torch.arange(225, 3, -2)
    assert torch.equal(out[idx], aug.render(render, raw[idx], ep[idx], frame[idx])[0])
    assert not aug.render(render, raw.fill_(100), ep, frame)[2].any()
    assert not aug.render(render, raw.zero_(), ep, frame)[0].any()
    raw[:, 15, 17] = 2500
    direct = DepthInput(depth_mode="near", blur=False)(raw)
    assert torch.allclose(direct[:, 0, 15, 17], torch.full((len(ep),), 0.5))
    assert torch.allclose(direct[:, 0, 15, 18], torch.full((len(ep),), -0.46))


def test_rigid_mount_filter_and_calibration():
    from pathlib import Path

    from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0_camera import visuals

    urdf = Path(__file__).resolve().parents[2] / "instinctlab/assets/resources/pgmt_g1/urdf/g1/main.urdf"
    all_links = [name for name, *_ in visuals(urdf)]
    active = [name for name, *_ in visuals(urdf, exclude_mount=True)]
    assert set(all_links) - set(active) == {"torso_link", "head_link", "logo_link"}
    assert len(all_links) - len(active) == 3
    assert {"left_wrist_yaw_link", "right_wrist_yaw_link", "waist_roll_link"} <= set(active)
    wp.init()
    with wp.ScopedDevice("cpu"):
        identity = [0, 0, 0, 0, 0, 0, 1]
        poses = wp.array([[identity, identity]], dtype=wp.transform)
        view = wp.empty(1, dtype=wp.transform)
        local = wp.empty((1, 2), dtype=wp.transform)
        relative = wp.empty((1, 2), dtype=wp.vec3)
        calibration = torch.zeros(1, 18)
        calibration[0, 0] = 0.02
        calibration[0, 4] = 0.03
        wp.launch(
            _camera,
            dim=(1, 2),
            inputs=[
                poses,
                0,
                wp.transform_identity(),
                view,
                wp.array([0, 1], dtype=int),
                wp.zeros(2, dtype=wp.vec3),
                local,
                relative,
                wp.from_torch(calibration),
            ],
            device="cpu",
        )
        torch.testing.assert_close(wp.to_torch(local)[0, 1], wp.to_torch(view)[0])
        torch.testing.assert_close(wp.to_torch(local)[0, 0], wp.to_torch(view)[0])
        assert abs(wp.to_torch(view)[0, 0].item() - 0.02) < 1e-6


@pytest.mark.parametrize("arm", ["r1", "r1-cl", "r1-ada"])
@torch.inference_mode()
def test_collection_imagination_reset_and_labels(arm):
    cfg = TemporalConfig("C10LN", architecture="t6", source="online", hoi=arm, depth_mode="near", chunk=8)
    n = 16
    enc = TemporalModel("t6", depth_mode="near", blur=cfg.blur).encoder.eval()
    assert not enc.pre.blur
    ids, step = torch.arange(n), torch.zeros(n, dtype=torch.long)
    state, hist = torch.zeros(n, 42), torch.zeros(n, 10, 93)
    state[:, 6] = 1
    frames = TemporalReplay(n, cfg, "cpu")
    clean = TemporalReplay(n, cfg, "cpu")
    terrain = SimpleNamespace(
        local=lambda xyz, yaw: (xyz[:, :1].expand(-1, 187), torch.ones(len(xyz), dtype=torch.bool))
    )
    images = []

    def render(pose, calibration=None):
        raw = torch.full((len(pose), 32, 48), 1000, dtype=torch.int16)
        images.append(raw)
        return raw

    runner = SimpleNamespace(
        depth=cfg,
        ids=ids,
        exposed=torch.zeros(n, dtype=torch.bool),
        visual=SimpleNamespace(active=enc, version=0, cfg=cfg),
        terrain=terrain,
        renderer=render,
        memory=torch.zeros(n, 64, dtype=torch.float16),
        held=torch.zeros(n, 64, dtype=torch.float16),
        z_sums=torch.zeros(129),
        valid=torch.zeros(n, dtype=torch.bool),
        version=torch.zeros(n, dtype=torch.int32),
        frames=frames,
        probes=SimpleNamespace(record=lambda *args: None),
        observation=torch.zeros(n, 1678),
        hoi=HOIDepth(arm, 42, 0, "cpu"),
        hoi_scratch=arm != "r1",
        hoi_preflight=False,
        ada=AdaptiveMask(torch.empty(1, 10, n), n, "cpu") if arm == "r1-ada" else None,
        hoi_counts=torch.zeros(11),
        hoi_episode=episodes(n),
        current_learning_iteration=53000,
    )
    env = SimpleNamespace(visual=runner.visual, horizon=32, renderer=render, hoi=runner.hoi)
    last_z = runner.held.clone()
    for t in range(271):
        if t == 7:
            step[:3] = 0
            if runner.hoi_scratch:
                runner.current_learning_iteration = 12345
            if runner.ada is not None:
                runner.ada.level.fill_(10)
        runner.collection_steps = 125112 + t
        rec = dict(episode_step=step, history=hist, motion=ids, family=ids * 0, level=ids * 0)
        images.clear()
        TemporalRunner.collection_actor_input(runner, state, rec)
        exposed = ids[step % 5 == 0]
        if len(exposed):
            clean.insert_exposure(
                exposed,
                torch.full((len(exposed), 32, 48), 1000, dtype=torch.int16),
                state[exposed],
                terrain,
                t,
                hist[exposed, -5:],
                step[exposed] == 0,
            )
            seen = torch.cat(images)
            row = (frames.count[exposed] - 1) % cfg.frames, exposed
            assert torch.equal(seen, frames.image[row])
            assert torch.equal(clean.height[row], frames.height[row])
            assert torch.equal(clean.mask[row], frames.mask[row])
        if t == 0:
            original = rec["hoi_episode"]
        if t == 7:
            assert not torch.equal(original[:3], rec["hoi_episode"][:3])
            assert torch.equal(original[3:], rec["hoi_episode"][3:])
        if t > 7:
            images.clear()
            env.visual_path = [last_z.float()]
            env.groups = TemporalEnv.camera_groups(env, env.hoi_step)
            actual = TemporalEnv.external_latent(env, state, 1, hist)
            if len(exposed):
                valid = env.groups[1][1]
                order = env.groups[0][1][valid]
                assert torch.equal(
                    torch.cat(images)[valid], frames.image[(frames.count[order] - 1) % cfg.frames, order]
                )
            torch.testing.assert_close(actual, runner.held.float(), atol=0.002, rtol=0.001)
            torch.testing.assert_close(env.memory, runner.memory, atol=0.001, rtol=0.001)
        last_z = runner.held.clone()
        env.memory = runner.memory.clone()
        env.hoi_episode = rec["hoi_episode"]
        env.hoi_step = step.clone()
        step += 1
    assert (frames.count >= cfg.frames).all() and torch.equal(clean.count, frames.count)
    assert torch.equal(clean.height, frames.height) and torch.equal(clean.mask, frames.mask)
    assert not torch.equal(clean.image, frames.image)


def test_only_explicit_migration_and_same_arm_resume():
    runner = SimpleNamespace(train_cfg={"seed": 42, "hoi_migrate": True}, rank=0, depth=SimpleNamespace(hoi="r1"))
    contract = dict(depth_schema="temporal-e0-ln-v2", depth=dict(architecture="t6"), rewards="unchanged")
    saved = dict(
        contract=contract,
        iteration=50000,
        warmup_complete=True,
        rank_states=[dict(generators=dict(depth=torch.tensor([8179]).view(torch.uint8)))],
    )
    new = dict(contract, depth=dict(architecture="t6", hoi="r1", depth_mode="near"), hoi_protocol=dict(source=None))
    check = TemporalRunner.check_hoi_source
    assert check(runner, saved, __file__, new) == new and runner.hoi_source
    assert "hoi" not in contract["depth"]
    bad = deepcopy(new)
    bad["rewards"] = "different"
    assert check(runner, saved, __file__, bad) != bad
    runner.train_cfg["hoi_migrate"] = False
    with pytest.raises(ValueError):
        check(runner, saved, __file__, new)
    saved["contract"] = deepcopy(new)
    assert check(runner, saved, __file__, new) == new
    # Preflight and production checkpoints must never compare equal.
    for field, value in (("preflight", True), ("augmentation_sha256", "changed"), ("ramp", 1)):
        wrong = deepcopy(new)
        wrong["hoi_protocol"][field] = value
        assert check(runner, saved, __file__, wrong) != wrong
    saved["contract"]["depth"]["hoi"] = "r0"
    assert check(runner, saved, __file__, new) != new
