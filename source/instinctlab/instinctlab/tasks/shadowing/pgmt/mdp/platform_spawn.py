"""Sample central-platform or exterior root positions without moving terrain origins."""

import torch


def platform_half_extents(generator, column_names, center_region_width):
    """Return safe central rectangles; flat/rough use an explicit central region."""
    extents = []
    for name in column_names:
        cfg = generator.sub_terrains[name]
        if hasattr(cfg, "step_width"):
            inner = [size - 2 * cfg.border_width for size in generator.size]
            count = int(min((size - cfg.platform_width) // (2 * cfg.step_width) + 1 for size in inner))
            half = [(size - 2 * count * cfg.step_width) / 2 for size in inner]
        else:
            width = getattr(cfg, "platform_width", center_region_width)
            inset = generator.horizontal_scale if hasattr(cfg, "slope_range") else 0.0
            half = [min(width, size) / 2 - inset for size in generator.size]
        if min(half) <= 0:
            raise ValueError(f"Invalid central spawn platform for {name}: {half}")
        extents.append(half)
    return extents


def sample_platform_offsets(body_xy, half_extents, margin):
    """Uniform root XY within the platform after accounting for the rotated pose."""
    footprint = torch.cat((body_xy, body_xy.new_zeros(len(body_xy), 1, 2)), dim=1)
    lower = -half_extents + margin - footprint.amin(dim=1)
    upper = half_extents - margin - footprint.amax(dim=1)
    feasible = (upper >= lower).all(dim=-1)
    if not feasible.all():
        indices = (~feasible).nonzero().flatten().tolist()
        raise ValueError(f"Reference pose does not fit the central spawn platform; reset rows {indices[:16]}")
    return lower + torch.rand_like(lower) * (upper - lower)


def _exterior_regions(half_extents, outer_half_width, margin):
    inner = half_extents + margin
    outer = torch.full_like(inner, outer_half_width)
    if not ((inner > 0) & (inner < outer)).all():
        raise ValueError("Off-platform spawn square must strictly contain the platform plus margin")
    # Disjoint left/right full-height strips and bottom/top strips between them.
    x, y = inner.unbind(-1)
    ox, oy = outer.unbind(-1)
    areas = torch.stack(((ox - x) * 2 * oy, (ox - x) * 2 * oy, 2 * x * (oy - y), 2 * x * (oy - y)), -1)
    lower = torch.stack(
        (torch.stack((-ox, -oy), -1), torch.stack((x, -oy), -1), torch.stack((-x, -oy), -1), torch.stack((-x, y), -1)),
        1,
    )
    upper = torch.stack(
        (torch.stack((-x, oy), -1), torch.stack((ox, oy), -1), torch.stack((x, -y), -1), torch.stack((x, oy), -1)),
        1,
    )
    return areas.sum(-1, keepdim=True), areas.cumsum(-1), lower, upper


def _sample_regions(regions, rows):
    area, cumulative, lower, upper = regions
    random = torch.rand(len(rows), 3, device=area.device, dtype=area.dtype)
    region = (random[:, :1] * area[rows] >= cumulative[rows]).sum(-1).clamp_max(3)
    lo, hi = lower[rows, region], upper[rows, region]
    return lo + random[:, 1:] * (hi - lo)


def sample_off_platform_offsets(half_extents, outer_half_width, margin):
    """Uniform XY in an outer square minus the central platform and its edge margin."""
    regions = _exterior_regions(half_extents, outer_half_width, margin)
    return _sample_regions(regions, torch.arange(len(half_extents), device=half_extents.device))


class RootSpawn:
    """Validate the static rectangles once per terrain column, before collection."""

    def __init__(self, extents, cfg):
        margin = cfg.spawn_platform_margin
        self.lower, self.upper = -extents + margin, extents - margin
        if not (self.upper >= self.lower).all():
            raise ValueError("Root does not fit the central spawn platform")
        if cfg.off_platform_spawn_probability:
            self.regions = _exterior_regions(
                extents.clamp_min(cfg.off_platform_half_width), cfg.off_platform_spawn_half_width, margin
            )

    def central(self, columns):
        lo, hi = self.lower[columns], self.upper[columns]
        return lo + torch.rand_like(lo) * (hi - lo)

    def exterior(self, delta, columns, outside):
        # One nonzero preserves the original order and RNG consumption even
        # for an empty exterior batch.
        rows = outside.nonzero(as_tuple=True)[0]
        delta[rows] = _sample_regions(self.regions, columns[rows])
