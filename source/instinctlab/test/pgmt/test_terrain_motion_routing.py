import torch
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.mdp.terrain_commands import TerrainMotion


def motion_command(pools, near_flat_levels):
    command = TerrainMotion.__new__(TerrainMotion)
    command._env = SimpleNamespace(device="cpu")
    command.cfg = SimpleNamespace(near_flat_motion_max_levels=near_flat_levels, motion_uniform_fraction=0.2)
    command.terrain = SimpleNamespace(column_names=["flat", "slope_up", "slope_down", "stairs_up"])
    command.motion = SimpleNamespace(terrain_motion_pools=pools)
    command.sampling_contract = {}
    command.stratum_failure = torch.zeros(5, 10, 4)
    command.walking_clip_count = 4
    command._configure_motion_pools()
    return command


def test_motion_pools_follow_newly_assigned_subterrain_and_level():
    nonflat = torch.tensor([False, True, False, True])
    command = motion_command(([0, 2], [1, 3]), {"slope_up": 1})
    columns = torch.tensor([0, 1, 1, 2, 3]).repeat(64)
    family = torch.tensor([0, 1, 1, 1, 2]).repeat(64)
    level = torch.tensor([9, 1, 2, 1, 0]).repeat(64)
    expected_nonflat = torch.tensor([False, False, True, True, True]).repeat(64)
    command.stratum_failure[0, 9, nonflat] = 1e6
    command.stratum_failure[2, 0, ~nonflat] = 1e6
    selected = command._sample_terrain_motions(family, level, columns)
    torch.testing.assert_close(nonflat[selected], expected_nonflat)
    assert set(selected.tolist()) == {0, 1, 2, 3}

    flat = command._sample_terrain_motions(family * 0, level * 0, None)
    assert not nonflat[flat].any()


def test_shared_motion_ids_are_eligible_in_both_pools():
    command = motion_command(([0, 2, 3], [2, 3]), {"slope_up": 1, "slope_down": 1})
    columns = torch.tensor([0, 1, 1, 2, 3]).repeat_interleave(128)
    family = torch.tensor([0, 1, 1, 1, 2]).repeat_interleave(128)
    level = torch.tensor([9, 1, 2, 1, 0]).repeat_interleave(128)
    rows = command._sample_terrain_motions(family, level, columns).chunk(5)
    assert [set(row.tolist()) for row in rows] == [{0, 2, 3}, {0, 2, 3}, {2, 3}, {0, 2, 3}, {2, 3}]


def test_single_source_draw_matches_the_original_distribution():
    command = motion_command(None, {})
    command.stratum_failure[1, 0] = torch.tensor([1.0, 0.0, 4.0, 2.0])
    family = torch.ones(64, dtype=torch.long)
    level = torch.zeros_like(family)
    weights = 1 + command.stratum_failure[family, level]
    expected = 0.8 * weights / weights.sum(-1, keepdim=True) + 0.2 / 4
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        actual = command._sample_terrain_motions(family, level, None)
        torch.manual_seed(42)
        torch.testing.assert_close(actual, torch.multinomial(expected, 1).squeeze(-1))


def test_standing_references_are_excluded_from_walking_draws():
    command = motion_command(None, {})
    command.walking_clip_count = 2
    command.stratum_failure[..., 2:] = 1e6
    indices = torch.zeros(256, dtype=torch.long)
    selected = command._sample_terrain_motions(indices, indices, indices)
    assert set(selected.tolist()) == {0, 1}
