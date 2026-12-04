"""Spatial contract and area-uniformity of mixed PGMT reset placement."""

import torch

import pytest

from instinctlab.tasks.shadowing.pgmt.mdp.platform_spawn import sample_off_platform_offsets


def test_exterior_spawns_respect_margin_and_uniform_area():
    torch.manual_seed(42)
    n = 100000
    extents = torch.tensor([1.0, 0.5]).expand(n, -1)
    points = sample_off_platform_offsets(extents, outer_half_width=3.0, margin=0.2)
    inner = extents + 0.2
    assert torch.all(points.abs() <= 3)
    assert torch.all((points.abs() >= inner).any(-1))
    assert torch.all(points.mean(0).abs() < 0.02)
    # Full-height side strips must be sampled in proportion to their area,
    # rather than choosing one of the four exterior strips with equal probability.
    observed = (points[:, 0].abs() >= 1.2).float().mean().item()
    expected = (6 - 2.4) * 6 / (36 - 2.4 * 1.4)
    assert abs(observed - expected) < 0.006


@pytest.mark.parametrize("half,outer,margin", [([1, 1], 1, 0.2), ([1, 1], 0.5, 0.2), ([-1, 1], 3, 0.2)])
def test_invalid_exterior_region_is_rejected(half, outer, margin):
    with pytest.raises(ValueError, match="strictly contain"):
        sample_off_platform_offsets(torch.tensor([half], dtype=torch.float32), outer, margin)


def test_no_selected_exterior_rows_is_supported():
    points = sample_off_platform_offsets(torch.empty(0, 2), 3, 0.2)
    assert points.shape == (0, 2)
