import numpy as np

import mujoco

from instinctlab.tasks.shadowing.pgmt.mm_play import spiral_staircase
from instinctlab.tasks.shadowing.pgmt.msic.mujoco_robot import G1_MJCF
from instinctlab.tasks.shadowing.pgmt.msic.scene_model import build_scene_model


def test_stacked_treads_keep_their_world_geometry_and_spawn_layer():
    scene = spiral_staircase
    model, _, _ = build_scene_model(scene.layout(0), 0.005, G1_MJCF, scene.add_staircase)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    hit = np.empty(1, np.int32)
    for level in range(4):
        for step in range(1, 10):
            geom = model.geom(f"flight_{level + 1}_tread_{step}")
            assert model.geom_bodyid[geom.id] == 0
            point = data.geom_xpos[geom.id].copy()
            expected = (10 * level + step) * 0.15125
            point[2] = expected + 0.7
            distance = mujoco.mj_ray(model, data, point, np.array([0.0, 0.0, -1.0]), groups, True, -1, hit)
            np.testing.assert_allclose(point[2] - distance, expected, atol=1e-5)
            np.testing.assert_allclose(scene.spawn_heights(point[:2], level), expected, atol=1e-5)
    for level, name in enumerate(scene.STOPS):
        x, y, z = data.site_xpos[model.site(name).id]
        np.testing.assert_allclose(scene.layout(level)["start_xy"], [x, y])
        np.testing.assert_allclose(scene.spawn_heights([x, y], level), z, atol=1e-6)
