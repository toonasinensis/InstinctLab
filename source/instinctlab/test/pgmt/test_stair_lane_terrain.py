import numpy as np
import torch
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.mdp.terrain_terminations import stair_lane_time_out
from instinctlab.tasks.shadowing.pgmt.selection import TERRAIN_FAMILIES, terrain_column_names
from instinctlab.tasks.shadowing.pgmt.stair_lane_terrain import (
    CLEAN_LANE_NAME,
    LANE_NAME,
    StairLaneTerrainCfg,
    stair_lane_layout,
    stair_lane_position,
    stair_lane_spawn_x,
    stair_lane_surface,
)
from instinctlab.utils.instinct_rl_cli import resolve_train_cfg


def test_lane_mesh_and_landings_follow_the_tread_and_width_schedule():
    cfg = StairLaneTerrainCfg(size=(20.4, 20.4))
    cfg.seed = 42
    for level in range(10):
        edges, widths, landings = stair_lane_layout(cfg, level, cfg.seed)
        np.testing.assert_allclose(edges[[0, -1]], [-7.8, 10.2])
        assert np.isclose(stair_lane_spawn_x(cfg.size[0] / 2), -9.0)
        assert ((1.0 <= widths) & (widths <= 1.4)).all()
        assert ((0.42 <= landings) & (landings <= 0.78)).all()
        np.testing.assert_allclose(landings.mean(), 0.60)
        assert np.unique(landings).size > 1
        lengths = np.diff(edges).reshape(cfg.cycles, -1)
        np.testing.assert_allclose(lengths[:, [0, 1, 2, 3, 5, 6, 7, 8]], 0.30)
        np.testing.assert_allclose(lengths[:, [4, 9]], landings)
        (mesh,), origin = cfg.function((level + 0.5) / 10, cfg)
        np.testing.assert_allclose(mesh.bounds[:, :2], [[0, 0], cfg.size])
        x, y, surface = stair_lane_surface(cfg, level, cfg.seed)
        spawn = x[1:] <= edges[0] + 1e-6
        centerline = np.searchsorted(y, 0) - 1
        np.testing.assert_allclose(surface[spawn], 0)
        np.testing.assert_allclose(np.unique(surface[:, centerline]), np.arange(5) * (0.02 + level / 9 * 0.23))
        on_stairs = (x[1:] + x[:-1]) / 2 >= edges[0]
        shoulder_cols = np.searchsorted(y, [-0.5, -0.4, 0.4, 0.5]) - 1
        shoulder_offsets = surface[on_stairs][:, shoulder_cols] - surface[on_stairs, centerline, None]
        assert shoulder_offsets.min() < -0.15
        assert shoulder_offsets.max() > 0.15
        assert (mesh.area_faces > 0).all()


def test_clean_lane_keeps_matching_steps_and_both_sides_at_zero():
    cluttered = StairLaneTerrainCfg(size=(20.4, 20.4))
    clean = cluttered.replace(clutter_enabled=False)
    for level in range(10):
        edges, widths, landings = stair_lane_layout(clean, level, 42)
        for a, b in zip((edges, widths, landings), stair_lane_layout(cluttered, level, 42), strict=True):
            np.testing.assert_array_equal(a, b)
        centers = (edges[:-1] + edges[1:]) / 2
        half_widths = np.repeat(widths / 2, len(centers) // len(widths))
        x, y, heights = stair_lane_surface(clean, level, 42)
        rows = np.searchsorted(x, centers) - 1
        for probe in (-half_widths - 0.03, half_widths + 0.03):
            np.testing.assert_array_equal(heights[rows, np.searchsorted(y, probe) - 1], 0)
        dirt_x, dirt_y, dirt_height = stair_lane_surface(cluttered, level, 42)
        np.testing.assert_allclose(
            heights[rows, np.searchsorted(y, 0.0) - 1],
            dirt_height[np.searchsorted(dirt_x, centers) - 1, np.searchsorted(dirt_y, 0.0) - 1],
        )


def test_lane_side_exit_distinguishes_center_platform_and_forward_finish():
    positions = torch.tensor([[-9.0, 0.9], [-7.6, 0.81], [4.5, 0.81], [9.0, 0.7], [10.3, 0.0], [10.3, 0.8], [2.0, 2.0]])
    origin = torch.full_like(positions, 20.0)
    sections = torch.tensor([[4.2, 0.8], [7.4, 0.9], [10.2, 0.75]]).expand(len(positions), -1, -1)
    enabled = torch.tensor([True, True, True, True, True, True, False])
    margins, finished = stair_lane_position(positions + origin, origin, sections, enabled)
    assert (margins > 0).tolist() == [False, True, False, False, False, True, False]
    assert finished.tolist() == [False, False, False, False, True, False, False]


def test_longer_time_limit_applies_only_to_stair_lane_assignments():
    terrain = SimpleNamespace(terrain_types=torch.tensor([10, 9, 11, 9]))
    command = SimpleNamespace(terrain=SimpleNamespace(stair_lane_columns=torch.tensor([False] * 10 + [True, True])))
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda _: command),
        scene=SimpleNamespace(terrain=terrain),
        max_episode_length=1500,
        episode_length_buf=torch.tensor([500, 500, 1500, 499]),
        step_dt=0.02,
    )
    assert stair_lane_time_out(env, ordinary_s=10.0).tolist() == [False, True, True, False]


def test_stair_lane_task_adds_two_columns_with_the_existing_stairs_family():
    root = "Instinct-PGMT-SuperMimic-T3_27-Newton-FlatTransition"
    previous, _ = resolve_train_cfg(f"{root}Boxes-v0", [])
    lane, _ = resolve_train_cfg(f"{root}StairLane-v0", [])
    old = previous.scene.terrain.terrain_generator
    new = lane.scene.terrain.terrain_generator
    assert terrain_column_names(new.sub_terrains, new.num_cols) == [
        *terrain_column_names(old.sub_terrains, old.num_cols),
        LANE_NAME,
        CLEAN_LANE_NAME,
    ]
    assert TERRAIN_FAMILIES[LANE_NAME] == TERRAIN_FAMILIES[CLEAN_LANE_NAME] == TERRAIN_FAMILIES["stairs_up"]
    assert new.sub_terrains[LANE_NAME].clutter_enabled
    assert not new.sub_terrains[CLEAN_LANE_NAME].clutter_enabled
    assert new.sub_terrains[LANE_NAME].width_range == new.sub_terrains[CLEAN_LANE_NAME].width_range == (1.0, 1.4)
    assert new.sub_terrains[LANE_NAME].steps_per_flight == new.sub_terrains[CLEAN_LANE_NAME].steps_per_flight == 4
    assert new.sub_terrains[LANE_NAME].cycles == new.sub_terrains[CLEAN_LANE_NAME].cycles == 5
    buffer = lane.scene.motion_reference.motion_buffers["SOMA"]
    assert buffer.path.endswith("motion_matching_10h.h5")
    assert buffer.motion_name_prefixes == ("forward_constant_", "forward_variable_")
    assert not lane.terminations.stair_lane_exit.time_out
    assert lane.episode_length_s == 30.0
    assert lane.terminations.time_out.params["ordinary_s"] == previous.episode_length_s
    assert not lane.commands.motion.flat_warmup
