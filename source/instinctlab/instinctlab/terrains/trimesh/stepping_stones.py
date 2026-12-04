# Copyright (c) 2026 ETH Zurich
# SPDX-License-Identifier: MIT
# Adapted from terrain-grounded-imagination/tgi/src/tgi/env/terrains.py.
"""Staggered stepping stones with a central platform and a physical pit floor."""

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass


def stone_rects(
    difficulty, size, rng, width_range, gap_range, height_limit, width_jitter=0.0, gap_jitter=0.0, transpose=False
):
    """Return (x0, x1, y0, y1, top_z), preserving the upstream strip layout and RNG order."""

    def lerp(bounds):
        return bounds[0] + difficulty * (bounds[1] - bounds[0])

    width = max(lerp(width_range) + rng.uniform(-width_jitter, width_jitter), min(width_range))
    gap = min(max(lerp(gap_range) + rng.uniform(-gap_jitter, gap_jitter), 0.0), max(gap_range))
    height = max(lerp(height_limit), 0.0)
    sx, sy = size[::-1] if transpose else size
    rects, y = [], 0.0
    while y < sy - 1e-6:
        y1 = min(sy, y + width)
        x = rng.uniform(0.0, width)
        if x - gap > 1e-6:
            rects.append((0.0, x - gap, y, y1, rng.uniform(-height, height)))
        while x < sx - 1e-6:
            rects.append((x, min(sx, x + width), y, y1, rng.uniform(-height, height)))
            x += width + gap
        y += width + gap
    if transpose:
        rects = [(y0, y1, x0, x1, z) for x0, x1, y0, y1, z in rects]
    return rects


def stepping_stones_terrain(difficulty, cfg):
    """Generate closed stone meshes, a start platform and a collidable floor below the gaps."""
    rng = np.random.default_rng(np.random.randint(2**31))
    difficulty = difficulty**cfg.progression
    depth = rng.uniform(*cfg.holes_depth_range)
    cx, cy, half = cfg.size[0] / 2, cfg.size[1] / 2, cfg.platform_width / 2

    def box(x0, x1, y0, y1, top):
        return trimesh.creation.box(
            (x1 - x0, y1 - y0, top + depth),
            trimesh.transformations.translation_matrix(((x0 + x1) / 2, (y0 + y1) / 2, (top - depth) / 2)),
        )

    meshes = [
        trimesh.creation.box(
            (*cfg.size, cfg.floor_thickness),
            trimesh.transformations.translation_matrix((cx, cy, -depth - cfg.floor_thickness / 2)),
        ),
        box(cx - half, cx + half, cy - half, cy + half, 0.0),
    ]
    rects = stone_rects(
        difficulty,
        cfg.size,
        rng,
        cfg.stone_width_range,
        cfg.stone_distance_range,
        cfg.stone_height_limit,
        cfg.width_jitter,
        cfg.gap_jitter,
        bool(rng.integers(2)),
    )
    for x0, x1, y0, y1, top in rects:
        if x0 < cx + half and x1 > cx - half and y0 < cy + half and y1 > cy - half:
            top = 0.0
        meshes.append(box(x0, x1, y0, y1, top))
    return meshes, np.array([cx, cy, 0.0])


@configclass
class MeshSteppingStonesTerrainCfg(SubTerrainBaseCfg):
    """Upstream TGI base terrain; difficulty is eased by ``progression`` before interpolation."""

    function = stepping_stones_terrain
    stone_width_range: tuple[float, float] = (0.6, 0.2)
    stone_distance_range: tuple[float, float] = (0.02, 0.25)
    stone_height_limit: tuple[float, float] = (0.0, 0.05)
    holes_depth_range: tuple[float, float] = (0.15, 2.0)
    progression: float = 1.5
    width_jitter: float = 0.05
    gap_jitter: float = 0.03
    platform_width: float = 2.0
    floor_thickness: float = 0.1
