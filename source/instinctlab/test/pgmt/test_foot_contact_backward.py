"""Check the derivative at a tied sole vertex and the extent of the terrain validity mask."""

import torch
from types import SimpleNamespace
from unittest.mock import patch

from instinctlab.tasks.shadowing.pgmt.foot_rewards import FootContactRewards
from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField


def test_first_lowest_vertex_receives_gradient_and_all_vertices_must_be_valid():
    vertices = torch.tensor([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]])
    field = HeightField(torch.zeros(5, 5), [-1.0, -1.0], 0.5)
    command = SimpleNamespace(
        foot_ids=[0, 1],
        reference=SimpleNamespace(cfg=SimpleNamespace(robot_model_path="", link_of_interests=["left", "right"])),
    )
    rewards = SimpleNamespace(
        command=command,
        foot_ids=torch.tensor(command.foot_ids),
        env=SimpleNamespace(device="cpu"),
        heightfield=field,
        body_com=torch.zeros(2, 2, 3),
        surface=lambda xy: (torch.tensor([0.0, 0.0, 1.0]).expand(*xy.shape[:-1], 3), None, None),
        dt=1.0,
    )
    cfg = dict(
        enabled=True,
        match=0.0,
        support=1.0,
        penetration=0.0,
        slip=0.0,
        height_scale=1.0,
        penetration_tolerance=0.0,
        penetration_scale=1.0,
    )
    with patch(
        "instinctlab.tasks.shadowing.pgmt.foot_rewards.collision_vertices",
        return_value={"left": vertices, "right": vertices},
    ):
        reward = FootContactRewards(rewards, cfg)
    reward.scale.fill_(1)

    position = torch.tensor([[[0.0, 0.0, 0.1]], [[0.9, 0.0, 0.1]]]).repeat(1, 2, 1).requires_grad_()
    rotation = torch.eye(3).repeat(2, 2, 1, 1).requires_grad_()
    velocities = torch.zeros_like(position)
    valid = torch.ones(2, 2)
    values = reward(
        torch.empty(2, 0), valid, valid, valid, torch.arange(2), (position, rotation, velocities, velocities)
    )
    # In the second environment the winning vertex is inside and the other one is outside.
    clearance = position[..., 2] + (rotation[..., 2, :] * vertices[0]).sum(-1)
    expected = -(clearance.square() * torch.tensor([[1.0], [0.0]])).mean(-1)
    torch.testing.assert_close(values[:, 1], expected)
    grads = torch.autograd.grad(values[:, 1].sum(), (position, rotation))
    reference = torch.autograd.grad(expected.sum(), (position, rotation))
    for actual, wanted in zip(grads, reference, strict=True):
        torch.testing.assert_close(actual, wanted)
