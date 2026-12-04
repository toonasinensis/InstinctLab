import torch
from types import SimpleNamespace

import pytest

from instinctlab.tasks.shadowing.pgmt.mdp.terrain_commands import TerrainMotion


def test_curriculum_accepts_motion_end_without_bypassing_failure_or_exposure():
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
        ),
        env=SimpleNamespace(
            scene=SimpleNamespace(terrain=terrain),
            termination_manager=SimpleNamespace(terminated=failed, get_term=terms.__getitem__),
        ),
        cfg=SimpleNamespace(
            motion_failure_decay=0.99, enable_terrain_curriculum=True, curriculum_off_platform_steps=50
        ),
        num_motions=1,
        motion_ids=torch.zeros(count, dtype=torch.long),
        stratum_visits=torch.zeros(5, 10, 1),
        stratum_failure=torch.zeros(5, 10, 1),
    )
    with pytest.raises(PlacementBoundary):
        TerrainMotion.reset_placement(command, torch.arange(count))
    torch.testing.assert_close(captured["ids"], torch.arange(8))
    torch.testing.assert_close(captured["success"], torch.tensor([True, True, False, False, False, True, False, False]))
    torch.testing.assert_close(captured["failed"], failed[:8])
