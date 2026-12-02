import numpy as np
import torch
from types import SimpleNamespace

import pytest

from instinctlab.tasks.shadowing.pgmt import flat_transition_terrain as transition
from instinctlab.tasks.shadowing.pgmt.selection import TERRAIN_FAMILIES, terrain_column_names
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_checkpoint import (
    restore_environment,
    validate_resume_contract,
)
from instinctlab.utils.instinct_rl_cli import resolve_train_cfg


def test_stairs_keep_the_center_clear_and_continue_into_flat_outer_ground():
    cfg = SimpleNamespace(size=(20.4, 20.4), step_width=0.3, step_height_range=(0.02, 0.25))
    for generate, center_z in ((transition.stairs_up, -2.5), (transition.stairs_down, 2.5)):
        (mesh,), origin = generate(0.99, cfg)
        radius = np.abs(mesh.vertices[:, :2] - origin[:2]).max(axis=1)
        np.testing.assert_allclose(origin, [10.2, 10.2, center_z])
        np.testing.assert_allclose(mesh.vertices[radius > 3.9001, 2], 0)
        np.testing.assert_allclose(mesh.vertices[:4, 2], center_z)
        np.testing.assert_allclose(np.diff(np.unique(mesh.vertices[:, 2])), 0.25)
        assert not np.any(mesh.area_faces <= 0)


def test_rough_blends_to_zero_at_both_flat_boundaries():
    cfg = SimpleNamespace(size=(20.4, 20.4), horizontal_scale=0.1, downsampled_scale=0.2, noise_step=0.005, seed=42)
    (inner, outer), origin = transition.rough(0.99, cfg)
    radius = np.abs(inner.vertices[:, :2] - origin[:2]).max(axis=1)
    flat = (radius <= 1.20001) | (radius >= 3.89999)
    np.testing.assert_allclose(inner.vertices[flat, 2], 0, atol=1e-10)
    np.testing.assert_allclose(outer.vertices[:, 2], 0)
    assert 0.02 < np.abs(inner.vertices[:, 2]).max() <= 0.05 + 1e-10


@pytest.mark.parametrize("level, amplitude", enumerate((10, 14, 18, 22, 26, 30, 33, 38, 42, 46)))
def test_discrete_boxes_have_legged_gym_curriculum_heights_and_clear_ground(level, amplitude):
    cfg = transition.DiscreteLowBoxesTerrainCfg(size=(20.4, 20.4), active_width=12.4)
    difficulty = (level + 0.5) / 10
    heights = transition._discrete_box_heights(difficulty, cfg)
    assert heights.shape == (124, 124)
    assert set(np.unique(heights)) <= {-amplitude, -amplitude // 2, 0, amplitude // 2, amplitude}
    assert heights.min() < 0 < heights.max()
    np.testing.assert_array_equal(heights[50:74, 50:74], 0)
    np.testing.assert_array_equal(transition._discrete_box_heights(difficulty, cfg), heights)
    (mesh,), origin = cfg.function(difficulty, cfg)
    np.testing.assert_allclose(origin, [10.2, 10.2, 0.0])
    np.testing.assert_allclose(mesh.bounds[:, :2], [[0.0, 0.0], [20.4, 20.4]])
    np.testing.assert_allclose(np.unique(mesh.vertices[:, 2]), np.unique(heights) * cfg.vertical_scale)
    radius = np.abs(mesh.vertices[:, :2] - origin[:2]).max(axis=1)
    np.testing.assert_allclose(mesh.vertices[(radius < 1.2 - 1e-6) | (radius > 6.2 + 1e-6), 2], 0)
    assert (mesh.area_faces > 0).all()


def test_discrete_boxes_sample_legged_gym_grid_and_overwrite_in_order(monkeypatch):
    expected_draws = iter(
        (
            ((10, 14, 18), 18),
            ((10, 14, 18), 14),
            (range(0, 78 - 18, 4), 20),
            (range(0, 78 - 14, 4), 20),
            ((-46, -23, 23, 46), 46),
            ((10, 14, 18), 10),
            ((10, 14, 18), 14),
            (range(0, 78 - 10, 4), 24),
            (range(0, 78 - 14, 4), 20),
            ((-46, -23, 23, 46), -23),
        )
    )

    def choice(options):
        expected, value = next(expected_draws)
        assert list(options) == list(expected)
        return value

    monkeypatch.setattr(transition, "_tile_rng", lambda *_: SimpleNamespace(choice=choice))
    cfg = transition.DiscreteLowBoxesTerrainCfg(num_obstacles=2)
    heights = transition._discrete_box_heights(0.95, cfg)
    assert heights[20, 20] == 46
    assert heights[25, 20] == -23
    assert heights[28, 28] == 0
    assert heights[35, 21] == 46
    assert list(expected_draws) == []


def test_boxes_task_reuses_the_existing_family_and_one_rough_column():
    root = "Instinct-PGMT-SuperMimic-T3_27-Newton-FlatTransition"
    base, _ = resolve_train_cfg(f"{root}-v0", [])
    boxes, _ = resolve_train_cfg(f"{root}Boxes-v0", [])
    play, _ = resolve_train_cfg(f"{root}Boxes-Play-v0", [])
    base_terrain = base.scene.terrain.terrain_generator
    terrain = boxes.scene.terrain.terrain_generator
    expected = terrain_column_names(base_terrain.sub_terrains, base_terrain.num_cols)
    expected[expected.index("rough")] = "boxes"
    assert terrain_column_names(terrain.sub_terrains, terrain.num_cols) == expected
    assert terrain_column_names(play.scene.terrain.terrain_generator.sub_terrains, terrain.num_cols) == expected
    assert TERRAIN_FAMILIES["boxes"] == 3
    assert terrain.sub_terrains["boxes"].active_width == 12.4
    assert play.scene.terrain.terrain_generator.sub_terrains["boxes"].active_width == 12.4
    assert boxes.commands.motion.flat_transition_terrain["active_width_m"] == 7.8
    assert boxes.commands.motion.flat_transition_terrain["boxes"]["active_width_m"] == 12.4
    for name in ("stairs_up", "stairs_down"):
        assert terrain.sub_terrains[name].step_height_range == (0.02, 0.25)


def test_full_resume_checks_unchanged_fields_when_migrating_the_terrain():
    saved = {
        "policy": {},
        "sampling": {
            "platform_spawn": {"center_region_width": 1.0, "margin": 0.2, "terrain_size": [20.4, 20.4]},
            "off_platform_half_width": 0.5,
            "motion_data_key": "source",
        },
    }
    target = {"policy": {}, "sampling": {**saved["sampling"], "flat_transition_terrain": {"center_width_m": 2.4}}}
    target["sampling"]["platform_spawn"] = {**saved["sampling"]["platform_spawn"], "center_region_width": 2.4}
    target["sampling"]["off_platform_half_width"] = 1.2
    with pytest.raises(ValueError, match="Resume configuration differs"):
        validate_resume_contract(saved, target)
    assert validate_resume_contract(saved, target, allow_flat_transition=True)
    assert not validate_resume_contract(target, target, allow_flat_transition=True)
    target["sampling"]["motion_data_key"] = "different"
    with pytest.raises(ValueError, match="Resume configuration differs"):
        validate_resume_contract(saved, target, allow_flat_transition=True)


def test_resume_allows_a_single_rough_column_to_become_boxes():
    saved_sampling = {
        "platform_spawn": {"center_region_width": 1.0},
        "terrain_columns": ["flat", "stairs_up", "rough", "rough"],
    }
    current_sampling = {
        **saved_sampling,
        "platform_spawn": {"center_region_width": 2.4},
        "terrain_columns": ["flat", "stairs_up", "boxes", "rough"],
        "flat_transition_terrain": {"center_width_m": 2.4, "boxes": {"active_width_m": 12.4}},
    }
    saved = {"policy": {}, "sampling": saved_sampling}
    current = {"policy": {}, "sampling": current_sampling}
    assert validate_resume_contract(saved, current, allow_flat_transition=True)
    with pytest.raises(ValueError, match="Resume configuration differs"):
        validate_resume_contract(saved, current)
    current_sampling["terrain_columns"] = ["flat", "boxes", "stairs_up", "rough"]
    with pytest.raises(ValueError, match="Resume configuration differs"):
        validate_resume_contract(saved, current, allow_flat_transition=True)


def test_resume_resets_only_the_boxes_curriculum_and_recomputes_spawn_origins():
    state = dict(
        failures=torch.ones(5, 10, 1),
        visits=torch.ones(5, 10, 1),
        levels=torch.tensor([4, 6, 8]),
        types=torch.tensor([0, 1, 2]),
        original_types=torch.tensor([0, 1, 2]),
        original_levels=torch.tensor([1, 2, 3]),
        original_curriculum=True,
        original_randomize=False,
        flat_warmup_active=False,
    )
    terrain = SimpleNamespace(
        terrain_levels=torch.zeros_like(state["levels"]),
        terrain_types=torch.zeros_like(state["types"]),
        terrain_origins=torch.arange(90).view(10, 3, 3),
        env_origins=torch.zeros(3, 3, dtype=torch.long),
    )
    command = SimpleNamespace(
        terrain=SimpleNamespace(column_names=["flat", "boxes", "rough"]),
        stratum_failure=torch.zeros_like(state["failures"]),
        stratum_visits=torch.zeros_like(state["visits"]),
        original_types=torch.zeros_like(state["original_types"]),
        original_levels=torch.zeros_like(state["original_levels"]),
        cfg=SimpleNamespace(),
        metrics={"flat_warmup": torch.empty(3)},
        started=torch.ones(3, dtype=torch.bool),
    )
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            scene=SimpleNamespace(terrain=terrain),
            termination_manager=SimpleNamespace(terminated=torch.ones(3, dtype=torch.bool)),
        ),
        reset=lambda: (None, {}),
    )
    runner = SimpleNamespace(
        env=env,
        logger=SimpleNamespace(episode_rewards=SimpleNamespace(running=torch.ones(3))),
        command=command,
        replay_buffer=[None],
    )
    restore_environment(runner, state, restart_box_levels=True)
    torch.testing.assert_close(terrain.terrain_levels, torch.tensor([4, 0, 8]))
    torch.testing.assert_close(command.original_levels, torch.tensor([1, 0, 3]))
    torch.testing.assert_close(terrain.env_origins, terrain.terrain_origins[[4, 0, 8], [0, 1, 2]])
    for tensor in (command.stratum_failure, command.stratum_visits):
        assert tensor.sum() == 40
        assert tensor[TERRAIN_FAMILIES["boxes"]].sum() == 0
