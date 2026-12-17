"""Reset a real G1 scene without external motion data or policy weights."""

import numpy as np

import pytest

from instinctlab.tasks.shadowing.pgmt.msic import pgmt_runtime
from instinctlab.tasks.shadowing.pgmt.msic.pgmt_terrain import build_scene


def _scene(tmp_path, mode, root_z):
    model, _, info = build_scene("box_test")
    names = ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"]
    command = dict(body_names=names, future_step_num=list(range(11)), spawn_height_mode=mode)
    motor = dict(
        joint_names_expr=[".*"], stiffness=1, damping=1, armature=0, effort_limit_sim=20, velocity_limit_sim=20
    )
    cfg = dict(
        episode_length_s=10,
        decimation=4,
        sim=dict(dt=0.005),
        commands=dict(motion=command),
        scene=dict(robot=dict(init_state=dict(joint_pos={}), actuators=dict(all=motor))),
        actions=dict(joint_pos=dict(scale=1)),
    )
    # Feet on opposite sides of the 40 cm box edge. Root over the lower floor.
    pos = np.tile([[0, 0, root_z], [0, 0.1, 0.05], [0, -0.1, 0.05]], (12, 1, 1))
    path = tmp_path / "motion.npz"
    np.savez(
        path,
        fps=50,
        body_names=names,
        joint_names=pgmt_runtime.JOINT_NAMES,
        joint_pos=np.zeros((12, 29)),
        joint_vel=np.zeros((12, 29)),
        body_pos_w=pos,
        body_quat_w=np.tile([1.0, 0, 0, 0], (12, 3, 1)),
        body_ang_vel_w=np.zeros_like(pos),
        body_lin_vel_w=np.zeros_like(pos),
    )
    np.savez(
        tmp_path / "motion.npz.contacts.npz",
        body_names=names,
        contact=np.ones((12, 3), bool),
        valid=np.ones((12, 3), bool),
        bottom=np.zeros((12, 3)),
    )
    return pgmt_runtime.PGMTMuJoCo(model, cfg, path, tmp_path, info, 0, start_xy=(1.25, 0.73), surface_placement=True)


def test_collision_support_and_airborne_reset(tmp_path):
    sim = _scene(tmp_path, "collision", 0.76)
    assert sim.support_z == pytest.approx(0.2)
    assert sim.reference_pose()[0][0, 2] == pytest.approx(0.96)
    info = sim.spawn_info
    assert info["penetration_m"] > 0.1
    assert info["total_lift_m"] == pytest.approx(info["penetration_m"] + 0.03 + info["collision_lift_m"])
    first = sim.data.qpos.copy()
    sim.reset()
    np.testing.assert_allclose(sim.data.qpos, first)
    sim.contacts[:] = False
    sim.motion["body_pos_w"][0, 0, 2] = 1.6
    sim.reset()
    assert sim.support_z == pytest.approx(0)
    assert sim.root_pos[2] == pytest.approx(1.63)


def test_mujoco_resolves_remaining_penetration(tmp_path, monkeypatch):
    monkeypatch.setattr(pgmt_runtime, "collision_depth", lambda *args: 0.0)
    sim = _scene(tmp_path, "collision", 0.76)
    assert sim.spawn_info["collision_lift_m"] > 0.0
    assert sim.data.time == 0 and sim.frame == 0
    bodies = sim.model.geom_bodyid
    assert all(c.dist >= -1e-6 for c in sim.data.contact if (bodies[c.geom1] == 0) != (bodies[c.geom2] == 0))


def test_legacy_surface_placement(tmp_path):
    sim = _scene(tmp_path, "legacy", 0.76)
    assert sim.spawn_info["placement_method"] == "surface"
    assert sim.spawn_info["clearance_m"] == 0.075
    assert sim.root_pos[2] == pytest.approx(0.4 + 0.76 + 0.075)
