"""CPU regression tests for the batched reset geometry."""

import math
import tempfile
import torch
from pathlib import Path

import warp as wp

from instinctlab.tasks.shadowing.pgmt.mdp.collision_spawn import CollisionSpawn
from instinctlab.tasks.shadowing.pgmt.mdp.contact_labels import collision_vertices
from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol.run import fingerprint


def test_collision_reset():
    # A link not present in the reference body list, with a cylinder imported as a capsule.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "arm.urdf"
        path.write_text("""<robot name="test">
              <link name="pelvis"/>
              <link name="arm"><collision><origin xyz="0.5 0 0"/>
                <geometry><cylinder radius="0.1" length="0.2"/></geometry>
              </collision></link>
              <joint name="swing" type="revolute"><parent link="pelvis"/><child link="arm"/>
                <axis xyz="0 1 0"/></joint>
            </robot>""")
        assert abs(collision_vertices(path)["arm"][:, 2].min() + 0.1) < 1e-6
        spawn = CollisionSpawn(path, ["swing"], "cpu")
    vertices = [[x, y, z] for lo, hi, z in [(-2, 0, 0), (0, 2, 0.25)] for x in (lo, hi) for y in (-2, 2)]
    mesh = wp.Mesh(
        points=wp.array(vertices, dtype=wp.vec3, device="cpu"),
        indices=wp.array([0, 2, 1, 1, 2, 3, 4, 6, 5, 5, 6, 7], dtype=int, device="cpu"),
    )
    pos = torch.tensor([[0, 0, 0.1], [0, 0, 0.1], [0, 0, 1.0], [0, 0, 0.1], [5, 0, 0.0]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 5)
    quat[1] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    angles = torch.zeros((5, 1))
    angles[3] = math.pi / 2
    pos[3, 0] = -1.0
    before = pos.clone()
    lift = spawn.lift(mesh, pos, quat, angles)
    # Higher step, lower step after yaw, airborne, arm rotated down, off mesh.
    torch.testing.assert_close(lift[:4], torch.tensor([0.38, 0.13, 0.03, 0.53]), atol=1e-5, rtol=0)
    assert torch.isinf(lift[4]) and torch.equal(before, pos)


def test_spawn_fingerprint():
    old = fingerprint({"commands": {"motion": {}}})
    legacy = fingerprint({"commands": {"motion": {"spawn_height_mode": "legacy"}}})
    collision = fingerprint({"commands": {"motion": {"spawn_height_mode": "collision"}}})
    assert old == legacy and old[0] != collision[0] and old[1] == collision[1]


def test_height187_defaults():
    from instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_scan187_cfg import G1PGMTScan187EnvCfg, G1PGMTSuperMimicEnvCfg

    base = G1PGMTSuperMimicEnvCfg()
    assert base.commands.motion.spawn_height_mode == "collision"
    assert G1PGMTScan187EnvCfg().commands.motion.spawn_height_mode == "legacy"
    assert base.terminations.root_height.params["threshold"] == 0.4
    assert base.terminations.root_tilt.params["threshold"] == 1.0
    assert base.terminations.body_error.params["threshold"] == 0.65
