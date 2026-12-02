import math
import numpy as np
import trimesh
from scipy.interpolate import RegularGridInterpolator

from isaaclab.terrains.height_field.utils import to_discrete_units
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

from .terrain_cfg import level_fraction

CENTER_WIDTH_M = 2.4
ACTIVE_WIDTH_M = 7.8
ROUGH_BLEND_M = 0.3


def _transition_rings(size, rings, *, cap=True):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    vertices = np.concatenate(
        [np.column_stack((corners * half + np.asarray(size) / 2, np.full(4, height))) for half, height in rings]
    )
    faces = [(0, 1, 2), (0, 2, 3)] if cap else []
    for inner in range(0, len(vertices) - 4, 4):
        outer = inner + 4
        for side in range(4):
            adjacent = (side + 1) % 4
            faces.extend(
                ((inner + side, outer + side, outer + adjacent), (inner + side, outer + adjacent, inner + adjacent))
            )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _half_widths(cfg, active_width=ACTIVE_WIDTH_M):
    if cfg.size[0] != cfg.size[1] or not CENTER_WIDTH_M < active_width < cfg.size[0]:
        raise ValueError(
            "Flat-transition terrain requires a square tile and an active area between the platform and tile widths"
        )
    return CENTER_WIDTH_M / 2, active_width / 2, cfg.size[0] / 2


def _origin(cfg, height):
    return np.array([cfg.size[0] / 2, cfg.size[1] / 2, height], dtype=float)


def _tile_rng(difficulty, cfg):
    return np.random.default_rng([getattr(cfg, "seed", None) or 0, round(difficulty * ((1 << 32) - 1))])


def slope(difficulty, cfg):
    center, active, outer = _half_widths(cfg)
    low, high = cfg.slope_range
    grade = low + (high - low) * level_fraction(difficulty)
    center_z = (active - center) * grade * (-1 if cfg.inverted else 1)
    mesh = _transition_rings(cfg.size, [(center, center_z), (active, 0), (outer, 0)])
    return [mesh], _origin(cfg, center_z)


def _stairs(difficulty, cfg, direction):
    center, active, outer = _half_widths(cfg)
    low, high = cfg.step_height_range
    riser = direction * (low + (high - low) * level_fraction(difficulty))
    treads = round((active - center) / cfg.step_width)
    if not math.isclose(treads * cfg.step_width, active - center):
        raise ValueError("Flat-transition stair width must divide the active band")
    center_z = -(treads + 1) * riser
    rings = [(center, center_z)]
    for i, radius in enumerate(np.linspace(center, active, treads + 1)):
        if i:
            rings.append((radius, (i - treads - 1) * riser))
        rings.append((radius, (i - treads) * riser))
    rings.append((outer, 0))
    return [_transition_rings(cfg.size, rings)], _origin(cfg, center_z)


def stairs_up(difficulty, cfg):
    return _stairs(difficulty, cfg, 1)


def stairs_down(difficulty, cfg):
    return _stairs(difficulty, cfg, -1)


def rough(difficulty, cfg):
    center, active, outer = _half_widths(cfg)
    axis = np.linspace(-active, active, round(2 * active / cfg.horizontal_scale) + 1)
    coarse = np.linspace(-active, active, round(2 * active / cfg.downsampled_scale) + 1)
    amplitude = 0.005 + 0.045 * level_fraction(difficulty)
    limit = round(amplitude / cfg.noise_step)
    rng = _tile_rng(difficulty, cfg)
    coarse_heights = rng.integers(-limit, limit + 1, size=(len(coarse), len(coarse))) * cfg.noise_step
    x, y = np.meshgrid(axis, axis, indexing="ij")
    xy = np.stack((x, y), axis=-1)
    radius = np.abs(xy).max(axis=-1)
    blend = np.clip(np.minimum(radius - center, active - radius) / ROUGH_BLEND_M, 0, 1)
    heights = blend * RegularGridInterpolator((coarse, coarse), coarse_heights)(xy)
    vertices = np.column_stack(((xy + np.asarray(cfg.size) / 2).reshape(-1, 2), heights.ravel()))
    index = np.arange(len(vertices)).reshape(x.shape)
    a, b, c, d = (array.ravel() for array in (index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]))
    faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    terrain = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    outer_floor = _transition_rings(cfg.size, [(active, 0), (outer, 0)], cap=False)
    return [terrain, outer_floor], _origin(cfg, 0)


def _discrete_box_heights(difficulty, cfg):
    cells = to_discrete_units(cfg.active_width, cfg.horizontal_scale)
    platform = to_discrete_units(CENTER_WIDTH_M, cfg.horizontal_scale)
    if (
        not math.isclose(cells * cfg.horizontal_scale, cfg.active_width)
        or not math.isclose(platform * cfg.horizontal_scale, CENTER_WIDTH_M)
        or (cells - platform) % 2
    ):
        raise ValueError("Boxes active area and central platform must share a centered height grid")
    level = round(9 * level_fraction(difficulty))
    amplitude = int((cfg.height_base + cfg.height_gain * (level / 10)) / cfg.vertical_scale)
    height_choices = (-amplitude, -amplitude // 2, amplitude // 2, amplitude)
    minimum, maximum = (to_discrete_units(size, cfg.horizontal_scale) for size in cfg.obstacle_size_range)
    sizes = range(minimum, maximum, 4)
    heights = np.zeros((cells, cells), dtype=np.int16)
    rng = _tile_rng(difficulty, cfg)
    for _ in range(cfg.num_obstacles):
        width, length = rng.choice(sizes), rng.choice(sizes)
        x = rng.choice(range(0, cells - width, 4))
        y = rng.choice(range(0, cells - length, 4))
        heights[x : x + width, y : y + length] = rng.choice(height_choices)
    start, stop = (cells - platform) // 2, (cells + platform) // 2
    heights[start:stop, start:stop] = 0
    return heights


def discrete_boxes(difficulty, cfg):
    _, active, outer = _half_widths(cfg, cfg.active_width)
    heights = _discrete_box_heights(difficulty, cfg)
    edges = np.r_[0, np.linspace(outer - active, outer + active, len(heights) + 1), 2 * outer]
    heights = np.pad(heights, 1)
    x_edges = np.r_[0, np.flatnonzero((heights[1:, :] != heights[:-1, :]).any(axis=1)) + 1, len(heights)]
    y_edges = np.r_[0, np.flatnonzero((heights[:, 1:] != heights[:, :-1]).any(axis=0)) + 1, len(heights)]
    z = heights[np.ix_(x_edges[:-1], y_edges[:-1])] * cfg.vertical_scale
    mesh = stepped_surface(edges[x_edges], edges[y_edges], z)
    return [mesh], _origin(cfg, 0)


def stepped_surface(x, y, z):
    x0, y0 = np.meshgrid(x[:-1], y[:-1], indexing="ij")
    x1, y1 = np.meshgrid(x[1:], y[1:], indexing="ij")
    vertices = np.stack((x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z), axis=-1).reshape(-1, 3)
    corners = np.arange(len(vertices)).reshape(*z.shape, 4)
    x_walls = np.stack((corners[:-1, :, 1], corners[1:, :, 0], corners[1:, :, 3], corners[:-1, :, 2]), axis=-1)
    y_walls = np.stack((corners[:, :-1, 2], corners[:, 1:, 1], corners[:, 1:, 0], corners[:, :-1, 3]), axis=-1)
    quads = np.concatenate((corners.reshape(-1, 4), x_walls[z[:-1, :] != z[1:, :]], y_walls[z[:, :-1] != z[:, 1:]]))
    faces = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    return trimesh.Trimesh(vertices=vertices, faces=faces)


@configclass
class DiscreteLowBoxesTerrainCfg(SubTerrainBaseCfg):
    function = discrete_boxes
    active_width: float = ACTIVE_WIDTH_M
    height_base: float = 0.05
    height_gain: float = 0.2
    horizontal_scale: float = 0.1
    vertical_scale: float = 0.005
    obstacle_size_range: tuple[float, float] = (1.0, 2.0)
    num_obstacles: int = 20


def configure(generator):
    for name, function in (
        ("slope_up", slope),
        ("slope_down", slope),
        ("stairs_up", stairs_up),
        ("stairs_down", stairs_down),
        ("rough", rough),
    ):
        cfg = generator.sub_terrains[name]
        cfg.function = function
        cfg.convert_to_heightfield = False
        if hasattr(cfg, "platform_width"):
            cfg.platform_width = CENTER_WIDTH_M
    return dict(center_width_m=CENTER_WIDTH_M, active_width_m=ACTIVE_WIDTH_M, rough_blend_m=ROUGH_BLEND_M)
