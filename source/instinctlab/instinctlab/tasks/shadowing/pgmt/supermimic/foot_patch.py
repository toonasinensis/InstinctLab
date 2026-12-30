"""World-model-only sole clearances, recomputed from the current imagined pose."""

import torch

import warp as wp

from isaaclab.utils.math import matrix_from_quat


@wp.func
def _tap(heights: wp.array2d(dtype=wp.int16), x: int, y: int):
    if 0 <= x and x < heights.shape[1] and 0 <= y and y < heights.shape[0]:
        return float(heights[y, x])
    return 0.0


@wp.kernel
def _sample_short(heights: wp.array2d(dtype=wp.int16), grid: wp.array(dtype=wp.vec2), out: wp.array(dtype=float)):
    i = wp.tid()
    u = ((grid[i][0] + 1.0) * 0.5) * float(heights.shape[1] - 1)
    v = ((grid[i][1] + 1.0) * 0.5) * float(heights.shape[0] - 1)
    x, y = int(wp.floor(u)), int(wp.floor(v))
    a = wp.lerp(_tap(heights, x, y), _tap(heights, x + 1, y), u - float(x))
    b = wp.lerp(_tap(heights, x, y + 1), _tap(heights, x + 1, y + 1), u - float(x))
    out[i] = wp.lerp(a, b, v - float(y))


@torch.library.custom_op("instinctlab::pgmt_short_foot", mutates_args=(), device_types="cuda")
def _sample_cuda(heights: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    # Keep the grid materialized at FP32 like the cuDNN reference. No XY gradient by design.
    result = grid.new_empty(grid.shape[:-1])
    wp.launch(
        _sample_short,
        dim=result.numel(),
        inputs=[
            wp.from_torch(heights[0, 0]),
            wp.from_torch(grid.reshape(-1, 2).contiguous(), dtype=wp.vec2),
            wp.from_torch(result.flatten()),
        ],
        stream=wp.stream_from_torch(torch.cuda.current_stream(grid.device)),
    )
    return result


@_sample_cuda.register_fake
def _fake_sample(heights, grid):
    return grid.new_empty(grid.shape[:-1])


class CompactFootField:
    """Quarter-mm storage, only for the detached XY queries used by FootPatch."""

    resolution = 0.01
    units = 4000.0

    def __init__(self, source):
        if source.resolution != self.resolution or source.smooth_heights is not None:
            raise ValueError("Compact storage is only for the unfiltered 1 cm foot raster")
        self.origin, self.extent = source.origin, source.extent
        # Never saturate a modified terrain silently. Bound workspace while packing.
        lo, hi = torch.aminmax(source.heights)
        if not bool((lo >= -32768 / self.units) & (hi <= 32767 / self.units)):
            raise ValueError("Terrain exceeds signed 16-bit range, disable compact_foot_field")
        self.heights = torch.empty_like(source.heights, dtype=torch.int16)
        for src, dst in zip(source.heights.flatten().split(2**22), self.heights.flatten().split(2**22), strict=True):
            dst.copy_((src * self.units).round())

    def query(self, xy):
        # Match grid_sample(align_corners=True, padding_mode="zeros") including border taps.
        grid = 2 * (xy - self.origin) / self.extent - 1
        if grid.is_cuda:
            value = _sample_cuda(self.heights, grid)
        else:
            value = torch.nn.functional.grid_sample(self.heights.float(), grid.reshape(1, 1, -1, 2), align_corners=True)
            value = value.reshape(xy.shape[:-1])
        return value / self.units, (grid.abs() <= 1).all(-1)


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
