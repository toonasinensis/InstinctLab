"""Bound the temporary storage of the non-differentiable PGMT sole search.

Each tile projects the same collision vertices as the dense einsum. Use the
same grid_sample operator for terrain heights, then keep the first argmin.
The caller still differentiates the selected point with ordinary Torch ops.
"""

import torch
from torch.nn import functional as F

import triton
import triton.language as tl


@triton.jit
def _rotate_row(row, x, y, z):
    # Preserve the three-term FP32 multiply-accumulate order of the K=3 bmm.
    return tl.fma(tl.load(row + 2), z, tl.fma(tl.load(row + 1), y, tl.load(row) * x))


@triton.jit
def _project(
    rotation, position, vertices, origin, extent, grid, valid, FEET: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    foot = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    keep = lane < N
    point = vertices + ((foot % FEET) * N + lane) * 3
    x = tl.load(point, keep, 0.0)
    y = tl.load(point + 1, keep, 0.0)
    z = tl.load(point + 2, keep, 0.0)
    px = tl.load(position + foot * 3) + _rotate_row(rotation + foot * 9, x, y, z)
    py = tl.load(position + foot * 3 + 1) + _rotate_row(rotation + foot * 9 + 3, x, y, z)
    gx = 2.0 * (px - tl.load(origin)) / tl.load(extent) - 1.0
    gy = 2.0 * (py - tl.load(origin + 1)) / tl.load(extent + 1) - 1.0
    index = (foot * N + lane) * 2
    tl.store(grid + index, gx, keep)
    tl.store(grid + index + 1, gy, keep)
    inside = (tl.abs(gx) <= 1.0) & (tl.abs(gy) <= 1.0)
    tl.store(valid + foot, tl.min((inside | (~keep)).to(tl.int32), axis=0))


@triton.jit
def _select(
    rotation, position, vertices, heights, offsets, indices, FEET: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    foot = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    keep = lane < N
    point = vertices + ((foot % FEET) * N + lane) * 3
    x = tl.load(point, keep, 0.0)
    y = tl.load(point + 1, keep, 0.0)
    z = tl.load(point + 2, keep, 0.0)
    pz = tl.load(position + foot * 3 + 2) + _rotate_row(rotation + foot * 9 + 6, x, y, z)
    height = tl.load(heights + foot * N + lane, keep, 0.0)
    # Non-finite rollouts must never select padded lanes or cause invalid loads.
    usable = keep & (tl.abs(pz - height) < float("inf"))
    clearance = tl.where(usable, pz - height, float("inf"))
    choice = tl.argmin(clearance, axis=0, tie_break_left=True)
    good = (choice >= 0) & (choice < N) & (tl.sum(usable.to(tl.int32), 0) == N)
    index = tl.where(good, choice, 0)
    tl.store(indices + foot, tl.where(good, index, -1))
    selected = vertices + ((foot % FEET) * N + index) * 3
    vx = tl.load(selected)
    vy = tl.load(selected + 1)
    vz = tl.load(selected + 2)
    for axis in tl.static_range(3):
        value = _rotate_row(rotation + foot * 9 + axis * 3, vx, vy, vz)
        tl.store(offsets + foot * 3 + axis, value)


@torch.library.custom_op("instinctlab::pgmt_sole_search", mutates_args=(), device_types="cuda")
def sole_search(
    rotation: torch.Tensor,
    position: torch.Tensor,
    vertices: torch.Tensor,
    raster: torch.Tensor,
    origin: torch.Tensor,
    extent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream detached search inputs without unrolling all tiles into the compiled reward graph."""
    rotation, position, vertices = rotation.contiguous(), position.contiguous(), vertices.contiguous()
    batch, feet = rotation.shape[:2]
    count = vertices.shape[1]
    block = triton.next_power_of_2(count)
    offsets = rotation.new_empty((batch, feet, 3))
    indices = rotation.new_empty((batch, feet), dtype=torch.long)
    valid = rotation.new_empty((batch, feet), dtype=torch.bool)
    # At 238 vertices/foot, 8192 states use ~45 MiB for XY plus the sampled heights.
    tile = 8192
    workspace = rotation.new_empty((1, 1, min(batch, tile) * feet * count, 2))
    for start in range(0, batch, tile):
        end = min(start + tile, batch)
        rows = (end - start) * feet
        grid = workspace[:, :, : rows * count]
        r, p = rotation[start:end], position[start:end]
        _project[(rows,)](r, p, vertices, origin, extent, grid, valid[start:end], feet, count, block, num_warps=2)
        heights = F.grid_sample(raster, grid, align_corners=True, padding_mode="zeros")
        _select[(rows,)](
            r, p, vertices, heights, offsets[start:end], indices[start:end], feet, count, block, num_warps=2
        )
        del heights
    # Fail closed before reward backward. Do not silently train on a substituted contact.
    ok = (indices >= 0) & (indices < count)
    torch._assert_async(ok.all(), "Invalid sole clearance or vertex index in PGMT imagination")
    return offsets, torch.where(ok, indices, 0), valid & ok


@sole_search.register_fake
def _fake_search(rotation, position, vertices, raster, origin, extent):
    batch, feet = rotation.shape[:2]
    return (
        rotation.new_empty((batch, feet, 3)),
        rotation.new_empty((batch, feet), dtype=torch.long),
        rotation.new_empty((batch, feet), dtype=torch.bool),
    )
