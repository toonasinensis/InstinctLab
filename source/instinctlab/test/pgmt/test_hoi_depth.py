"""Phase 1.0 first-surface and missing-exposure contract. CPU only, no optimizer."""

import numpy as np
import torch
from dataclasses import asdict
from types import SimpleNamespace

import mujoco
import warp as wp

from instinctlab.tasks.shadowing.pgmt.msic.depth import DepthCamera
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import DepthInput
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0_camera import _rays
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal import TemporalModel
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_live import TemporalConfig, TemporalInference


def test_clip_before_blur():
    raw = torch.full((1, 36, 64), 900, dtype=torch.int16)
    raw[0, 8, 10:16] = torch.tensor([0, 40, 100, 370, 2500, 3200])
    actual = DepthInput(depth_mode="near")(raw)
    expected = DepthInput()(raw[:, 2:-2, 8:-8].clamp(100, 2500))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.equal(DepthInput()(raw), actual)


@torch.no_grad()
def test_missing_frame_and_archive_fallback():
    for arch, source in (("t1", "ema"), ("t6", "online")):
        cfg = TemporalConfig("C10LN", architecture=arch, source=source, depth_mode="near")
        model = TemporalModel(arch)
        contract = dict(depth=asdict(cfg))
        saved = dict(
            supermimic=dict(contract=contract),
            depth=dict(online=model.state_dict(), target=model.encoder.state_dict()),
        )
        live = TemporalInference.load(torch.nn.Identity(), saved, "cpu", None, source)
        assert live.encoder.pre.depth_mode == "near"
        history = torch.zeros(1, 930)
        raw = torch.full((1, 32, 48), 550, dtype=torch.int16)
        first = live.expose(raw, history).clone()
        before = live.memory.clone()
        assert torch.equal(live.expose(torch.zeros_like(raw), history), first)
        assert torch.equal(live.memory, before)
        assert not torch.equal(live.expose(torch.full_like(raw, 2500), history), first)
        del contract["depth"]["depth_mode"]
        archived = TemporalInference.load(torch.nn.Identity(), saved, "cpu", None, source)
        assert archived.encoder.pre.depth_mode == "v2"


def test_mujoco_closest_surface():
    cfg = dict(
        parent="torso",
        convention="opengl",
        far_m=2.5,
        position=(0, 0, 0),
        rotation=(0, 0, 0, 1),
        resolution=(64, 36),
        crop_xy=(8, 2),
        fov_deg=(87, 58),
    )
    camera = DepthCamera(cfg, depth_mode="near")
    for surfaces, expected in (((0.05, 1.0), 100), ((0.68,), 680), ((3.2,), 2500), ((), 2500)):
        planes = "".join(f'<geom type="plane" pos="0 0 -{z}" size="0 0 0.1"/>' for z in surfaces)
        model = mujoco.MjModel.from_xml_string(
            f'<mujoco><worldbody>{planes}<body name="torso" mocap="true"/></worldbody></mujoco>'
        )
        sim = SimpleNamespace(model=model, data=mujoco.MjData(model))
        mujoco.mj_forward(model, sim.data)
        assert (camera.capture(sim) == expected).all()
        if len(surfaces) == 2:
            assert (DepthCamera(cfg).capture(sim) == 1000).all()


def test_warp_closest_surface():
    with wp.ScopedDevice("cpu"):

        def plane(z):
            points = wp.array([(-5, -5, -z), (5, -5, -z), (0, 6, -z)], dtype=wp.vec3)
            return wp.Mesh(points, wp.array([0, 1, 2], dtype=int))

        robot = plane(0.05)
        ids = wp.array([robot.id], dtype=wp.uint64)
        radii = wp.array([100.0], dtype=float)
        view = wp.array([[0, 0, 0, 0, 0, 0, 1]], dtype=wp.transform)
        local = view.reshape((1, 1))
        offset = wp.zeros((1, 1), dtype=wp.vec3)
        out = wp.zeros((1, 3, 5), dtype=wp.int16)
        mask = wp.zeros(out.shape, dtype=wp.bool)
        for z, include, clip, expected in (
            (0.05, False, True, 100),
            (0.68, False, True, 680),
            (0.68, True, True, 100),
            (0.68, True, False, 680),
            (3.2, False, True, 2500),
            (3.2, False, False, 0),
        ):
            ground = plane(z)
            args = [ground.id, ids, radii, view, local, offset, out, mask, include, clip, 3.0, 3.0, None]
            wp.launch(_rays, dim=out.shape, inputs=args, device="cpu")
            assert np.all(out.numpy() == expected)
            assert np.all(mask.numpy() == (include and clip))
