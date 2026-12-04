import numpy as np

import mujoco

from instinctlab.tasks.shadowing.pgmt.mm_play.lidar import LidarHeightScanner
from instinctlab.tasks.shadowing.pgmt.mm_play.lidar.mapping import RollingElevationMap
from instinctlab.tasks.shadowing.pgmt.mm_play.lidar.native import kernels


def test_heightfield_first_returns_match_mujoco():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <asset><hfield name="field" nrow="7" ncol="9" size="1.3 0.8 0.9 0.2"/></asset>
          <worldbody><geom type="hfield" hfield="field"/></worldbody>
        </mujoco>
        """)
    rng = np.random.default_rng(42)
    model.hfield_data[:] = rng.uniform(size=model.hfield_data.size)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    beams = rng.normal(size=(256, 3))
    beams /= np.linalg.norm(beams, axis=1, keepdims=True)
    for origin in ([0.2, -0.1, 1.5], [1.4, 0.2, 0.1], [0.3, 0.2, -0.5], [0.0, 0.0, 0.02]):
        origin = np.array(origin)
        expected = np.empty(len(beams))
        geom = np.empty(1, np.int32)
        for i, direction in enumerate(beams):
            expected[i] = mujoco.mj_ray(model, data, origin, direction, None, True, -1, geom)
        ids = np.full(len(beams), -1, np.int32)
        ranges = np.full(len(beams), -1.0)
        kernels().intersect_heightfield(
            model.hfield_data, 9, 7, model.hfield_size[0], origin, beams, len(beams), 0, 40.0, ids, ranges
        )
        np.testing.assert_allclose(ranges, expected, atol=1e-8)
        np.testing.assert_array_equal(ids >= 0, expected >= 0)


def test_height_sampling_uses_cell_centres_and_nearest_policy_neighbour():
    elevation = RollingElevationMap()
    elevation.lower = np.array([-80, -80])
    x, y = np.meshgrid(np.arange(17) / 10 - 0.4, np.arange(11) / 10 - 0.5, indexing="ij")
    xy = np.column_stack((x.ravel(), y.ravel()))
    for policy_x, height in [(0.0, 0.1), (0.2, 0.3)]:
        col, row = np.floor(np.array([policy_x, 0]) / elevation.resolution - elevation.lower - 0.5).astype(int)
        elevation.layers[2, row : row + 2, col : col + 2] = 1
        elevation.layers[0, row : row + 2, col : col + 2] = height + np.array([[0, 0.02], [0.04, 0.06]])
    heights = elevation.sample(xy, 0.85).reshape(17, 11)
    np.testing.assert_allclose(heights[:6], 0.13 - 0.85, atol=1e-6)
    np.testing.assert_allclose(heights[6:], 0.33 - 0.85, atol=1e-6)


def test_blind_terrain_does_not_leak_into_policy_scan():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <geom type="plane" size="0 0 0.01"/>
            <geom type="box" pos="0 0 0.1" size="0.1 0.1 0.1"/>
            <body name="pelvis" pos="0 0 0.85">
              <freejoint/>
              <geom type="sphere" size="0.02" group="2"/>
              <body name="waist_yaw_link" pos="0 0 0.109">
                <joint name="waist_yaw_joint" axis="0 0 1"/>
                <geom type="sphere" size="0.02" group="2"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """)
    data = mujoco.MjData(model)
    x, y = np.meshgrid(np.linspace(-0.4, 1.2, 17), np.linspace(-0.5, 0.5, 11), indexing="ij")
    xy = np.column_stack((x.ravel(), y.ravel()))
    scanner = LidarHeightScanner(model, xy)
    pelvis = model.body("pelvis").id
    for frame in range(12):
        data.time = frame * 0.1
        mujoco.mj_forward(model, data)
        scanner.update(data)
        heights, points = scanner.scan(data, data.xpos[pelvis], data.xquat[pelvis])

    assert len(scanner.returns) > 187
    np.testing.assert_allclose(scanner.returns[:, 2], 0.0, atol=1e-5)
    assert heights.shape == (1, 187)
    assert heights.dtype == np.float32
    np.testing.assert_allclose(points[:, :2], xy, atol=1e-6)
    np.testing.assert_allclose(heights, -0.85, atol=1e-5)
    np.testing.assert_allclose(points[:, 2], 0.0, atol=1e-5)

    data.qpos[:2] = [0.2, 0.3]
    data.qpos[3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    data.time = 0
    mujoco.mj_forward(model, data)
    scanner.reset()
    heights, points = scanner.scan(data, data.xpos[pelvis], data.xquat[pelvis])
    np.testing.assert_allclose(points[:, 0], 0.2 - xy[:, 1], atol=1e-6)
    np.testing.assert_allclose(points[:, 1], 0.3 + xy[:, 0], atol=1e-6)
    assert np.isfinite(heights).all()

    last_heights, last_points = heights.copy(), points.copy()
    model.geom_group[:2] = 5
    data.qpos[0] += 10
    data.time = 0.1
    mujoco.mj_forward(model, data)
    heights, points = scanner.scan(data, data.xpos[pelvis], data.xquat[pelvis])
    assert scanner.returns.shape == (0, 3)
    np.testing.assert_array_equal(heights, last_heights)
    np.testing.assert_array_equal(points, last_points)
    assert scanner.last_valid_stamp == 0.0
    scanner.reset()
    heights, points = scanner.scan(data, data.xpos[pelvis], data.xquat[pelvis])
    np.testing.assert_array_equal(heights, np.zeros((1, 187), np.float32))
    assert not points.size
    assert scanner.last_valid_stamp is None
