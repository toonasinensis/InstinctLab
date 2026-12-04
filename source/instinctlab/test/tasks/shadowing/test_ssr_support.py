import torch

import pytest

from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
from instinctlab.tasks.shadowing.pgmt.ssr_walkrun.support import soft_stance_deficiency


def ramp():
    axis = torch.linspace(-1, 1, 41, dtype=torch.float64)
    return HeightField(0.3 * axis[None].expand(41, -1), (-1, -1), 0.05)


def test_stance_coordinate_gradient_matches_finite_differences():
    field = ramp()
    points = torch.tensor([[[[0.123, 0.217, 0.052], [0.173, 0.257, 0.067]]]], requires_grad=True, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda p: soft_stance_deficiency(p, field, 0.02, 0.01), (points,))
    gradient = torch.autograd.grad(soft_stance_deficiency(points, field, 0.02, 0.01).sum(), points)[0]
    assert gradient[..., 0].abs().min() > 0
    assert gradient[..., 2].abs().min() > 0
    assert torch.isfinite(gradient).all()


def test_final_ssr_reward_reaches_translation_and_foot_rotation():
    field = ramp()
    translation = torch.tensor([0.123, 0.217, 0.052], dtype=torch.float64, requires_grad=True)
    pitch = torch.tensor(0.17, dtype=torch.float64, requires_grad=True)
    offsets = torch.tensor([-0.08, 0.01, 0.05], dtype=torch.float64)
    points = translation + torch.stack((offsets * pitch.cos(), offsets * 0, -offsets * pitch.sin()), -1)
    deficiency = soft_stance_deficiency(points[None, None], field, 0.02, 0.01)
    reward = 0.25 * 0.02 * torch.exp(-deficiency.sum(-1).square() / 0.0625)
    position_grad, rotation_grad = torch.autograd.grad(reward.sum(), (translation, pitch))
    assert torch.isfinite(position_grad).all() and torch.isfinite(rotation_grad)
    assert position_grad[[0, 2]].abs().min() > 0
    assert rotation_grad.abs() > 0


def test_height_gradient_moves_sole_toward_surface_on_either_side():
    field = HeightField(torch.zeros(41, 41, dtype=torch.float64), (-1, -1), 0.05)
    points = torch.tensor([[[[0.123, 0.217, 0.01], [0.173, 0.257, -0.01]]]], requires_grad=True, dtype=torch.float64)
    gradient = torch.autograd.grad(soft_stance_deficiency(points, field, 0.02, 0.01).sum(), points)[0]
    assert gradient[0, 0, 0, 2] > 0  # Minimizing deficiency lowers an elevated sole.
    assert gradient[0, 0, 1, 2] < 0  # And raises a sole below the surface.


def test_step_edge_provides_horizontal_reward_gradient():
    heights = torch.zeros(41, 41, dtype=torch.float64)
    heights[:, 21:] = 0.2
    field = HeightField(heights, (-1, -1), 0.05)
    points = torch.tensor([[[[0.037, 0.217, 0.2]]]], requires_grad=True, dtype=torch.float64)
    deficiency = soft_stance_deficiency(points, field, 0.02, 0.01)
    gradient = torch.autograd.grad(deficiency.sum(), points)[0]
    assert gradient[0, 0, 0, 0] < 0  # Minimization moves onto the upper step.
    assert 0 < deficiency.item() < 1


def test_map_padding_is_not_mistaken_for_support():
    field = HeightField(torch.zeros(41, 41, dtype=torch.float64), (-1, -1), 0.05)
    points = torch.tensor([[[[0.123, 0.217, 0.0], [1.2, 0.217, 0.0]]]], dtype=torch.float64)
    deficiency = soft_stance_deficiency(points, field, 0.02, 0.01)
    assert deficiency.item() == pytest.approx(0.5, abs=1e-7)
