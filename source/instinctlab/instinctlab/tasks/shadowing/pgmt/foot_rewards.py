"""Differentiable two-foot contact rewards shared by real and imagined states."""

import torch
from importlib.util import find_spec

from .heightfield import HeightField
from .mdp.contact_labels import collision_vertices
from .tensor_math import cross, quat_apply, quat_apply_inverse


class FootContactRewards:
    names = ("match", "support", "penetration", "slip")

    def __init__(self, rewards, cfg, *, fused_search=False):
        self.rewards, self.cfg = rewards, cfg
        self.feet = rewards.foot_ids
        vertices = collision_vertices(rewards.command.reference.cfg.robot_model_path)
        names = rewards.command.reference.cfg.link_of_interests
        self.points = torch.stack(
            [
                torch.as_tensor(vertices[names[index]], device=rewards.env.device, dtype=torch.float32)
                for index in rewards.command.foot_ids
            ]
        )
        self.weights = self.points.new_tensor([cfg["match"], -cfg["support"], -cfg["penetration"], -cfg["slip"]])
        self.scale = self.points.new_zeros(())
        self._sole_search = None
        if (
            fused_search
            and self.points.is_cuda
            and torch.version.cuda is not None
            and type(rewards.heightfield) is HeightField
            and rewards.heightfield.heights.dtype == torch.float32
            and 0 < self.points.shape[1] <= 256
            and find_spec("triton") is not None
        ):
            from .foot_search import sole_search

            self._sole_search = sole_search

    def set_updates(self, updates):
        age = updates - self.cfg["warmup_updates"]
        self.scale.fill_(self.cfg["enabled"] * max(0.0, min(1.0, age / self.cfg["ramp_updates"])))

    def __call__(self, state, probability, reference, valid, ids, bodies=None):
        if not self.cfg["enabled"]:
            return state.new_zeros(len(state), 4)
        positions, rotations, velocities, angular = self.rewards.bodies(state, ids) if bodies is None else bodies
        rotation = rotations[:, self.feet]
        position = positions[:, self.feet, None]
        selected_gradient = torch.is_grad_enabled() and self.rewards.heightfield.smooth_heights is None
        search_rotation = rotation.detach() if selected_gradient else rotation
        search_position = position.detach() if selected_gradient else position
        if selected_gradient and self._sole_search is not None and rotation.dtype == position.dtype == torch.float32:
            field = self.rewards.heightfield
            offset, index, surface_valid = self._sole_search(
                search_rotation, search_position, self.points, field.heights, field.origin, field.extent
            )
        else:
            offsets = torch.einsum("bfij,fvj->bfvi", search_rotation, self.points)
            points = search_position + offsets
            height, in_bounds = self.rewards.heightfield.query(points[..., :2])
            surface_valid = in_bounds.all(-1)
            clearance, index = (points[..., 2] - height).min(-1)
            gather = index[..., None, None].expand(-1, -1, 1, 3)
            offset = offsets.gather(2, gather).squeeze(2)
        if selected_gradient:
            # min(dim) sends its gradient only to the first winning vertex.
            # Keep the dense search's exact TF32 forward value for that vertex.
            gather = index[..., None, None].expand(-1, -1, 1, 3)
            vertex = self.points.expand(len(state), -1, -1, -1).gather(2, gather).squeeze(2)
            offset = offset + ((rotation - rotation.detach()) @ vertex[..., None]).squeeze(-1)
            closest = position.squeeze(2) + offset
            selected_height, _ = self.rewards.heightfield.query(closest[..., :2])
            clearance = closest[..., 2] - selected_height
        else:
            closest = points.gather(2, gather).squeeze(2)
        # Body velocities are COM velocities; evaluate slip at the selected sole point.
        com = (rotation @ self.rewards.body_com[ids][:, self.feet, :, None]).squeeze(-1)
        velocity = velocities[:, self.feet] + cross(angular[:, self.feet], offset - com, dim=-1)
        normal, _, _ = self.rewards.surface(closest[..., :2])
        tangent = velocity - (velocity * normal).sum(-1, keepdim=True) * normal
        reference, valid = reference[:, self.feet], valid[:, self.feet]
        valid = valid * surface_valid
        match = ((reference * probability + (1 - reference) * (1 - probability)) * valid).sum(-1)
        match = match / valid.sum(-1).clamp_min(1)
        support = ((clearance / self.cfg["height_scale"]).square() * reference * valid).mean(-1)
        penetration = (
            (torch.relu(-clearance - self.cfg["penetration_tolerance"]) / self.cfg["penetration_scale"])
            .square()
            .mean(-1)
        )
        slip = (probability * tangent.square().sum(-1)).mean(-1)
        return torch.stack((match, support, penetration, slip), -1) * self.weights * self.scale * self.rewards.dt
