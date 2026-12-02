import numpy as np
import torch

from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

from .flat_transition_terrain import CENTER_WIDTH_M, stepped_surface
from .terrain_cfg import level_fraction

LANE_NAME = "stairs_lane"
CLEAN_LANE_NAME = "stairs_lane_clean"
LANE_NAMES = (LANE_NAME, CLEAN_LANE_NAME)


def stair_lane_spawn_x(tile_half_length):
    return CENTER_WIDTH_M / 2 - tile_half_length


def stair_lane_start_x(tile_half_length):
    return CENTER_WIDTH_M - tile_half_length


def stair_lane_layout(cfg, level, seed):
    rng = np.random.default_rng([seed or 0, level])
    widths = rng.uniform(*cfg.width_range, size=cfg.cycles)
    steps = cfg.steps_per_flight
    end = cfg.size[0] / 2
    start = stair_lane_start_x(end)
    mean_landing = (end - start) / (2 * cfg.cycles) - steps * cfg.tread_depth
    offsets = rng.uniform(-cfg.landing_jitter, cfg.landing_jitter, size=(cfg.cycles, 2))
    landings = mean_landing + offsets - offsets.mean()
    if landings.min() <= 0:
        raise ValueError("Stair lane tile is too short for its flights and landings")
    lengths = np.full((cfg.cycles, 2 * steps + 2), cfg.tread_depth)
    lengths[:, [steps, -1]] = landings
    edges = np.r_[start, start + lengths.ravel().cumsum()]
    edges[-1] = end
    return edges, widths, landings


def _clutter_edges(rng, low, high, spacing):
    edges = np.linspace(low, high, max(1, round((high - low) / spacing)) + 1)
    edges[1:-1] += rng.uniform(-0.25, 0.25, edges.size - 2) * (edges[1] - edges[0])
    return edges


def stair_lane_surface(cfg, level, seed):
    fraction = level / 9
    edges, widths, _ = stair_lane_layout(cfg, level, seed)
    half_x, half_y = np.asarray(cfg.size) / 2
    half_widths = widths / 2
    x = np.r_[-half_x, edges]
    y = np.r_[-half_y, -half_widths, half_widths, half_y]
    if cfg.clutter_enabled:
        rng = np.random.default_rng([seed or 0, level, 1])
        protected = cfg.clear_width / 2
        x_clutter = _clutter_edges(rng, edges[0], edges[-1], cfg.clutter_piece_size)
        y_left = _clutter_edges(rng, -cfg.clutter_half_width, -protected, cfg.clutter_piece_size * 0.8)
        y_right = _clutter_edges(rng, protected, cfg.clutter_half_width, cfg.clutter_piece_size * 0.8)
        y_clutter = np.r_[y_left, y_right]
        x = np.r_[x, x_clutter]
        y = np.r_[y, y_clutter]
    x = np.unique(np.round(x, 5))
    y = np.unique(np.round(y, 5))
    local_x, local_y = (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2
    low, high = cfg.riser_range
    rise = low + fraction * (high - low)
    steps = cfg.steps_per_flight
    cycle = np.r_[np.arange(1, steps + 1), steps, np.arange(steps - 1, -1, -1), 0]
    segment = np.searchsorted(edges[1:], local_x).clip(max=cfg.cycles * len(cycle) - 1)
    in_run = local_x >= edges[0]
    height = rise * cycle[segment % len(cycle)] * in_run
    inside = np.abs(local_y)[None, :] < half_widths[segment // len(cycle), None]
    surface = height[:, None] * inside
    if not cfg.clutter_enabled:
        return x, y, surface

    shape = (len(x_clutter) - 1, len(y_clutter) - 1)
    fine = rng.choice((-1.0, -0.65, -0.27, 0.22, 0.60, 1.0), size=shape)
    coarse = rng.uniform(-1.0, 1.0, size=((shape[0] + 3) // 4, (shape[1] + 2) // 3))
    coarse = coarse.repeat(4, axis=0).repeat(3, axis=1)[: shape[0], : shape[1]]
    low, high = cfg.clutter_height_range
    amplitude = low + fraction * (high - low)
    offsets = amplitude * (0.72 * fine + 0.28 * coarse)
    x_block = (np.searchsorted(x_clutter, local_x) - 1).clip(0, shape[0] - 1)
    y_block = (np.searchsorted(y_clutter, local_y) - 1).clip(0, shape[1] - 1)
    shoulder = (np.abs(local_y) > protected) & (np.abs(local_y) < cfg.clutter_half_width)
    surface += offsets[np.ix_(x_block, y_block)] * (in_run[:, None] & shoulder[None, :])
    return x, y, surface


def stair_lane(difficulty, cfg):
    level = round(9 * level_fraction(difficulty))
    x, y, surface = stair_lane_surface(cfg, level, getattr(cfg, "seed", None))
    half_x, half_y = np.asarray(cfg.size) / 2
    return [stepped_surface(x + half_x, y + half_y, surface)], np.array([half_x, half_y, 0.0])


def stair_top_exit_margin(x, bounds):
    return torch.maximum(bounds[..., 0] - x, x - bounds[..., 1])


def stair_lane_position(xy, origin, sections, enabled):
    x, y = (xy - origin).unbind(-1)
    ends, half_widths = sections.unbind(-1)
    index = (x.unsqueeze(-1) >= ends).sum(-1, keepdim=True).clamp_max(ends.shape[-1] - 1)
    half_width = half_widths.gather(-1, index).squeeze(-1)
    margin = torch.where(enabled & (x >= stair_lane_start_x(ends[..., -1])), y.abs() - half_width, -torch.inf)
    finished = enabled & (x >= ends[..., -1]) & (margin <= 0)
    return margin, finished


@configclass
class StairLaneTerrainCfg(SubTerrainBaseCfg):
    function = stair_lane
    tread_depth: float = 0.30
    riser_range: tuple[float, float] = (0.02, 0.25)
    width_range: tuple[float, float] = (1.0, 1.4)
    cycles: int = 5
    steps_per_flight: int = 4
    landing_jitter: float = 0.09
    clear_width: float = 0.78
    clutter_enabled: bool = True
    clutter_half_width: float = 3.4
    clutter_piece_size: float = 0.29
    clutter_height_range: tuple[float, float] = (0.28, 0.95)
