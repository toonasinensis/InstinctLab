import torch
from types import SimpleNamespace

import pytest

from instinctlab.tasks.shadowing.pgmt.mdp.terrain_commands import TerrainMotion
from instinctlab.tasks.shadowing.pgmt.mdp.terrain_context import TerrainContext


@pytest.mark.parametrize("require_center_exit", [False, True])
def test_curriculum_accepts_motion_end_without_bypassing_failure_or_exposure(require_center_exit):
    # timeout, motion-end, failed completion, outside completion, insufficient
    # exposure, flat completion, initial truncation, tile exit, first spawn.
    count = 9
    failed = torch.tensor([False, False, True, False, False, False, False, False, False])
    terms = {
        "time_out": torch.tensor([True, False, False, False, False, False, False, False, False]),
        "motion_end": torch.tensor([False, True, True, True, True, True, False, False, True]),
        "initial_time_out": torch.tensor([False, False, False, False, False, False, True, False, False]),
        "tile_exit": torch.tensor([False, False, False, True, False, False, False, True, False]),
    }
    captured = {}

    class PlacementBoundary(Exception):
        """Stop after the real curriculum decision, before unrelated spawn work."""

    def update_origins(ids, success, failure):
        captured.update(ids=ids.clone(), success=success.clone(), failed=failure.clone())
        raise PlacementBoundary

    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_type="generator"), update_env_origins=update_origins)
    command = SimpleNamespace(
        started=torch.tensor([True] * 8 + [False]),
        terrain=SimpleNamespace(
            family=torch.tensor([2, 2, 2, 2, 2, 0, 2, 2, 2]),
            level=torch.zeros(count, dtype=torch.long),
            outside=terms["tile_exit"],
            off_platform_steps=torch.tensor([51, 51, 51, 51, 50, 0, 51, 51, 51]),
            crossed_center_boundary=torch.tensor([True, True, True, True, True, False, True, True, True]),
        ),
        env=SimpleNamespace(
            scene=SimpleNamespace(terrain=terrain),
            termination_manager=SimpleNamespace(terminated=failed, get_term=terms.__getitem__),
        ),
        cfg=SimpleNamespace(
            motion_failure_decay=0.99,
            enable_terrain_curriculum=True,
            curriculum_off_platform_steps=50,
            curriculum_require_center_exit=require_center_exit,
        ),
        num_motions=1,
        motion_ids=torch.zeros(count, dtype=torch.long),
        stratum_visits=torch.zeros(5, 10, 1),
        stratum_failure=torch.zeros(5, 10, 1),
    )
    with pytest.raises(PlacementBoundary):
        TerrainMotion.reset_placement(command, torch.arange(count))
    torch.testing.assert_close(captured["ids"], torch.arange(8))
    torch.testing.assert_close(
        captured["success"],
        torch.tensor([True, True, False, False, require_center_exit, not require_center_exit, False, False]),
    )
    torch.testing.assert_close(captured["failed"], failed[:8])


def test_center_exit_tracks_each_episode_and_uses_square_boundary():
    generator = SimpleNamespace(
        curriculum=True, num_rows=10, num_cols=1, sub_terrains={"flat": SimpleNamespace(proportion=1)}, size=(20, 20)
    )
    terrain = SimpleNamespace(
        cfg=SimpleNamespace(terrain_type="generator", terrain_generator=generator),
        terrain_origins=torch.zeros(10, 1, 3),
        terrain_levels=torch.zeros(2),
        terrain_types=torch.zeros(2),
    )
    feet = torch.zeros(2, 2, 3)
    contacts = torch.ones(2, 2, dtype=torch.bool)
    command = SimpleNamespace(
        env=SimpleNamespace(
            num_envs=2, step_dt=0.02, scene=SimpleNamespace(terrain=terrain, env_origins=torch.zeros(2, 3))
        ),
        cfg=SimpleNamespace(
            curriculum_require_center_exit=True, off_platform_half_width=0.5, support_filter_seconds=0.1
        ),
        device="cpu",
        foot_ids=[0, 1],
        body_pos_w=feet,
        robot_body_pos_w=feet,
        anchor_pos_w=torch.zeros(2, 3),
        robot_anchor_pos_w=torch.zeros(2, 3),
        reference_contacts=contacts,
        reference_contact_valid=contacts,
    )
    context = TerrainContext(command)

    def plane(xy):
        height = torch.zeros_like(xy[..., 0])
        return height, torch.zeros((*height.shape, 3)), torch.ones_like(height, dtype=torch.bool)

    context.query = plane
    command.anchor_pos_w[:, 0] = torch.tensor([0.8, 0.5])
    command.robot_anchor_pos_w[:, 0] = 0.8
    context.update(reset_ids=torch.arange(2))
    context.update()
    assert context.crossed_center_boundary.tolist() == [False, True]
    command.robot_anchor_pos_w[0, :2] = 0.5
    context.update()
    command.robot_anchor_pos_w[0, 1] = -0.51
    context.update(reset_ids=torch.tensor([1]))
    assert context.crossed_center_boundary.tolist() == [True, False]
