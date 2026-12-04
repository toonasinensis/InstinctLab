import numpy as np

import mujoco

from instinctlab.tasks.shadowing.pgmt.msic.file_terrain import FileTerrainScanner, TerrainFiles
from instinctlab.tasks.shadowing.pgmt.msic.mujoco_robot import G1_MJCF


def test_obj_terrain_uses_the_same_world_heights_for_preview_collisions_and_scans(tmp_path):
    path = tmp_path / "offset.obj"
    path.write_text("v 5 -4 1\nv 7 -4 3\nv 5 -3 1.5\nv 7 -3 3.5\nf 1 2 4 3\n")
    files = TerrainFiles([path], [tmp_path])
    assert files.labels == {"obj-1": "offset.obj"}
    assert files.initial == "obj-1"
    assert TerrainFiles(directories=[tmp_path]).initial is None
    surface = files.get("obj-1")
    assert surface.bounds == [[5.0, 7.0], [-4.0, -3.0]]
    aspect = surface.preview("obj-1", 3)
    assert aspect["bounds"] == surface.bounds
    np.testing.assert_allclose(aspect["heights"][1][1], 2.25)
    model, _, _ = surface.build("obj-1", 0.005, G1_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points = np.array([[5.3, -3.92], [6.6, -3.4], [12.0, 0.0]])
    expected = np.array([1.34, 2.9, surface.floor])
    scanner = FileTerrainScanner(surface, model, points)
    np.testing.assert_allclose(scanner.heights(data, points), expected, atol=1e-6)
    np.testing.assert_allclose(surface.heights(points), expected, atol=1e-6)
    try:
        surface.valid_spawn((0, 0))
    except ValueError as error:
        assert "XY" in str(error)
    else:
        raise AssertionError("An out-of-bounds spawn was accepted")
