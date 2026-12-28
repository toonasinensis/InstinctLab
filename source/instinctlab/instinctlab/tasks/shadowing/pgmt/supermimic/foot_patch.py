"""World-model-only sole clearances, recomputed from the current imagined pose."""

import torch

from isaaclab.utils.math import matrix_from_quat


class FootPatch:
    """Two ankle-local grids on a separate, fixed 1 cm raster.

    Compile the leg transforms from the reward FK's URDF at setup. Both legs
    and all joints are evaluated together, without walking the full robot at
    every world-model step. The raster is local to this environment/rank and
    is deliberately not a model parameter or a checkpoint buffer.
    """

    width = 70
    resolution = 0.01

    def __init__(self, kinematics, field):
        if field.resolution != self.resolution:
            raise ValueError("Foot patch requires an independently sampled 1 cm height field")
        self.field = field
        chains = []
        for index in kinematics.tracked:
            chain = []
            while index > 0:
                chain.append(index)
                index = kinematics.parents[index]
            chains.append(chain[::-1])
        if len(chains) != 2 or any(len(chain) != 6 for chain in chains):
            raise ValueError("Expected two six-joint G1 legs")
        ids = [[kinematics.joint_ids[i] for i in chain] for chain in chains]
        if min(map(min, ids)) < 0:
            raise ValueError("Each leg transform must be a revolute joint")
        device = field.heights.device
        links = torch.tensor(chains, device=device)
        self.joints = torch.tensor(ids, device=device)
        self.axes = kinematics.axis[links]
        self.fused_constants = None
        rotation = kinematics.rotation[links]
        x, y, z = kinematics.axis[links].unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(2, 6, 3, 3)
        # Rodrigues: T(q) = T(0) + R0 K sin(q) + R0 K^2 (1 - cos(q)).
        self.rest = torch.eye(4, device=device).expand(2, 6, 4, 4).clone()
        self.rest[..., :3, :3] = rotation
        self.rest[..., :3, 3] = kinematics.offset[links]
        self.sine = torch.zeros_like(self.rest)
        self.bend = torch.zeros_like(self.rest)
        self.sine[..., :3, :3] = rotation @ skew
        self.bend[..., :3, :3] = rotation @ skew @ skew
        gx, gy = torch.meshgrid(
            torch.linspace(-0.15, 0.15, 7, device=device),
            torch.linspace(-0.10, 0.10, 5, device=device),
            indexing="ij",
        )
        grid = torch.stack((gx, gy, torch.zeros_like(gx)), -1).reshape(-1, 3)
        self.grid = grid + grid.new_tensor((0.039, 0.0, -0.035))

    def enable_fused_poses(self):
        self.fused_constants = (
            self.joints.int(),
            self.rest[..., :3, 3].contiguous(),
            self.rest[..., :3, :3].contiguous(),
            self.axes,
        )

    def poses(self, state):
        if self.fused_constants is not None and state.is_cuda:
            from .utils.g1_ankles import ankle_poses

            pose, _ = ankle_poses(state, *self.fused_constants)
            return pose[:, :, 0], pose[:, :, 1:]
        q = state[:, 13:][:, self.joints][..., None, None]
        transforms = self.rest + self.sine * q.sin() + self.bend * (1 - q.cos())
        hip, knee, ankle = (transforms[:, :, ::2] @ transforms[:, :, 1::2]).unbind(2)
        local = (hip @ knee) @ ankle
        world = matrix_from_quat(state[:, 3:7])[:, None] @ local[..., :3, :]
        return world[..., 3] + state[:, None, :3], world[..., :3]

    def __call__(self, state):
        return self.clearance(*self.poses(state))

    def clearance(self, position, rotation):
        points = position[:, :, None] + torch.einsum("bfij,pj->bfpi", rotation, self.grid)
        # Only the lookup coordinates are stopped. The point Z and all its
        # pose derivatives remain part of the multi-step loss and actor BPTT.
        ground, _ = self.field.query(points[..., :2].detach())
        return (points[..., 2] - ground).clamp(-5, 5).flatten(1)
