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


def sample_off_platform_offsets(half_extents, outer_half_width, margin):
    """Uniform XY in an outer square minus the central platform and its edge margin."""
    inner = half_extents + margin
    outer = torch.full_like(inner, outer_half_width)
    if not ((inner > 0) & (inner < outer)).all():
        raise ValueError("Off-platform spawn square must strictly contain the platform plus margin")
    # Disjoint left/right full-height strips and bottom/top strips between them.
    x, y = inner.unbind(-1)
    ox, oy = outer.unbind(-1)
    areas = torch.stack(((ox - x) * 2 * oy, (ox - x) * 2 * oy, 2 * x * (oy - y), 2 * x * (oy - y)), -1)
    random = torch.rand(len(inner), 3, device=inner.device, dtype=inner.dtype)
    region = (random[:, :1] * areas.sum(-1, keepdim=True) >= areas.cumsum(-1)).sum(-1).clamp_max(3)
    lower = torch.stack(
        (torch.stack((-ox, -oy), -1), torch.stack((x, -oy), -1), torch.stack((-x, -oy), -1), torch.stack((-x, y), -1)),
        1,
    )
    upper = torch.stack(
        (torch.stack((-x, oy), -1), torch.stack((ox, oy), -1), torch.stack((x, -y), -1), torch.stack((x, oy), -1)),
        1,
    )
    rows = torch.arange(len(inner), device=inner.device)
    lo, hi = lower[rows, region], upper[rows, region]
    return lo + random[:, 1:] * (hi - lo)
