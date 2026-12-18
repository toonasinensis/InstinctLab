"""Fixed world terrain with differentiable, yaw-aligned sampling coordinates.

The mesh is rasterized once. Autograd differentiates coordinates, not the mesh,
so imagination needs neither a differentiable simulator nor ray-query adjoints.

Two optional modes (both off by default, which keeps the original behaviour):

* ``scan_mode="nearest"``: the yaw-aligned policy/WM height scan reads the
  nearest raster node, like a gridded elevation map, and carries no gradient
  with respect to the scan coordinates. Bilinear scans turn a step into a
  one-cell ramp that real elevation maps do not produce.
* ``grad_sigma > 0``: point queries (root ground, support, foot terms) keep the
  sharp bilinear value but take their coordinate gradient from the raster
  blurred by a Gaussian of this standard deviation in metres (straight-through).
  A sharp raster's slope is zero on flat cells and one-cell spikes at edges.
"""

import torch
from torch import nn
from torch.nn import functional as F


@torch.library.custom_op("instinctlab::pgmt_fixed_terrain_heights", mutates_args=(), device_types="cuda")
def _bilinear_heights(raster: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Keep the exact grid_sample forward. A registered op lets AOTAutograd cache its callers."""
    return F.grid_sample(raster, grid, align_corners=True, padding_mode="zeros")


@_bilinear_heights.register_fake
def _fake_heights(raster, grid):
    return raster.new_empty((grid.shape[0], raster.shape[1], grid.shape[1], grid.shape[2]))


def _save_grid(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _grid_backward(ctx, grad):
    raster, grid = ctx.saved_tensors
    # Only coordinates vary. Avoid allocating and clearing a full terrain gradient per query.
    _, grad_xy = torch.ops.aten.grid_sampler_2d_backward.default(grad, raster, grid, 0, 0, True, [False, True])
    return None, grad_xy


_bilinear_heights.register_autograd(_grid_backward, setup_context=_save_grid)


class HeightField(nn.Module):
    def __init__(self, heights, origin_xy, resolution, scan=None, scan_mode="bilinear", grad_sigma=0.0):
        super().__init__()
        if heights.ndim != 2 or min(heights.shape) < 2 or not torch.isfinite(heights).all():
            raise ValueError("Height field must be a finite [y,x] raster with at least two samples per axis")
        if resolution <= 0:
            raise ValueError("Height field resolution must be positive")
        self.register_buffer("heights", heights.detach()[None, None])
        self.register_buffer("origin", heights.new_tensor(origin_xy).detach())
        self.resolution = float(resolution)
        self.register_buffer("extent", heights.new_tensor([heights.shape[1] - 1, heights.shape[0] - 1]) * resolution)
        # Native GridPatternCfg(ordering="yx") uses meshgrid(x,y,indexing="ij"):
        # X is the slow index. Keep checkpoint ordering, even though raster rows are Y.
        scan = scan or dict(size=(2.0, 2.0), spacing=0.1, offset=(0.0, 0.0))
        axes = [
            torch.linspace(
                -size / 2, size / 2, round(size / scan["spacing"]) + 1, device=heights.device, dtype=heights.dtype
            )
            + offset
            for size, offset in zip(scan["size"], scan["offset"])
        ]
        x, y = torch.meshgrid(
            *axes,
            indexing="ij",
        )
        self.register_buffer("local_xy", torch.stack((x, y), -1).reshape(-1, 2))
        if scan_mode not in ("bilinear", "nearest"):
            raise ValueError(f"Unknown height scan mode: {scan_mode}")
        if grad_sigma < 0:
            raise ValueError("Height gradient blur must be non-negative")
        self.scan_mode, self.grad_sigma = scan_mode, float(grad_sigma)
        self.register_buffer("smooth_heights", gaussian_blur(self.heights, self.grad_sigma / self.resolution) if grad_sigma else None)

    def _sample(self, raster, xy):
        coordinates = 2 * (xy - self.origin) / self.extent - 1
        # One shared input raster, not B duplicated copies of the full terrain.
        grid = coordinates.reshape(1, 1, -1, 2)
        if raster.is_cuda and grid.requires_grad and not raster.requires_grad:
            sampled = _bilinear_heights(raster, grid)
        else:
            sampled = F.grid_sample(raster, grid, align_corners=True, padding_mode="zeros")
        return sampled.reshape(xy.shape[:-1]), (coordinates.abs() <= 1).all(-1)

    def query(self, xy):
        sampled, valid = self._sample(self.heights, xy)
        if self.smooth_heights is not None and torch.is_grad_enabled():
            smooth, _ = self._sample(self.smooth_heights, xy)
            sampled = sampled.detach() + smooth - smooth.detach()
        return sampled, valid

    def query_nearest(self, xy):
        """Nearest raster node; no gradient with respect to ``xy``. Same validity and zero padding as ``query``."""
        valid = ((2 * (xy - self.origin) / self.extent - 1).abs() <= 1).all(-1)
        index = ((xy.detach() - self.origin) / self.resolution).round().long()
        rows, columns = self.heights.shape[-2:]
        heights = self.heights[0, 0, index[..., 1].clamp(0, rows - 1), index[..., 0].clamp(0, columns - 1)]
        return torch.where(valid, heights, torch.zeros_like(heights)), valid

    def local(self, position, yaw):
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        x, y = self.local_xy.unbind(-1)
        xy = torch.stack((c * x - s * y, s * x + c * y), -1) + position[:, None, :2]
        heights, valid = self.query_nearest(xy) if self.scan_mode == "nearest" else self.query(xy)
        return (heights - position[:, 2:3]).clamp(-5, 5), valid.all(-1)

    @classmethod
    @torch.no_grad()
    def from_context(cls, context, resolution=0.05, scan_mode="bilinear", grad_sigma=0.0):
        terrain = context.env.scene.terrain
        if terrain.cfg.terrain_type == "plane":
            # The flat task also needs explicit finite bounds for rollout validity.
            origins = context.env.scene.env_origins[:, :2]
            lo, hi = origins.amin(0) - 100, origins.amax(0) + 100
        else:
            origins = terrain.terrain_origins[..., :2].reshape(-1, 2)
            generator = terrain.cfg.terrain_generator
            half_tile = origins.new_tensor(generator.size) / 2
            # Cover the existing mesh border, excluding its outermost ray edge.
            border = max(float(generator.border_width) - resolution, 0)
            lo, hi = origins.amin(0) - half_tile - border, origins.amax(0) + half_tile + border
        counts = ((hi - lo) / resolution).ceil().long() + 1
        x = torch.arange(int(counts[0]), device=lo.device) * resolution + lo[0]
        y = torch.arange(int(counts[1]), device=lo.device) * resolution + lo[1]
        # Bound temporary memory independently of raster resolution (1 cm maps
        # have 25 times as many samples as 5 cm maps).
        values = torch.empty(len(y) * len(x), device=lo.device)
        for begin in range(0, values.numel(), 65536):
            indices = torch.arange(begin, min(begin + 65536, values.numel()), device=lo.device)
            chunk = torch.stack((x[indices % len(x)], y[indices // len(x)]), -1)
            height, _, valid = context.query(chunk)
            if not valid.all():
                raise ValueError("Terrain bake contains ray misses; refusing to invent a floor")
            values[begin : begin + len(indices)] = height
        return cls(
            values.reshape(len(y), len(x)),
            lo,
            resolution,
            getattr(context.env.cfg, "height_scan", None),
            scan_mode=scan_mode,
            grad_sigma=grad_sigma,
        )


def gaussian_blur(raster, sigma_cells):
    """Separable Gaussian blur of a [1,1,H,W] raster with replicated borders (sigma in cells)."""
    radius = max(1, int(round(3 * sigma_cells)))
    offsets = torch.arange(-radius, radius + 1, device=raster.device, dtype=raster.dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma_cells).square())
    kernel = kernel / kernel.sum()
    blurred = F.conv2d(F.pad(raster, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
    return F.conv2d(F.pad(blurred, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1)).detach()
