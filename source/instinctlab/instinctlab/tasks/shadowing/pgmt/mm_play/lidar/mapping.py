import numpy as np

from .inpainting import Inpainting
from .native import kernels


class RollingElevationMap:
    width = 160
    resolution = 0.025

    def __init__(self):
        self.fuse = kernels().fuse
        self.inpaint = Inpainting()
        self.layers = np.zeros((7, self.width, self.width), dtype=np.float32)
        self.sums = np.empty_like(self.layers)
        self.reset()

    def reset(self):
        self.lower = None
        self.stamp = None
        self.layers.fill(0)

    def update(self, points, origin, stamp):
        if self.stamp is not None and (stamp < self.stamp or stamp - self.stamp > 10):
            self.reset()
        lower = np.floor(origin[:2] / self.resolution).astype(np.int64) - self.width // 2
        if self.lower is not None and np.any(self.lower != lower):
            dx, dy = lower - self.lower
            if max(abs(dx), abs(dy)) >= self.width:
                self.layers.fill(0)
            else:
                self.layers = np.roll(self.layers, (-dy, -dx), axis=(1, 2))
                if dx:
                    self.layers[:, :, slice(-dx, None) if dx > 0 else slice(None, -dx)] = 0
                if dy:
                    self.layers[:, slice(-dy, None) if dy > 0 else slice(None, -dy), :] = 0
        self.lower = lower
        self.sums.fill(0)
        delta = 0 if self.stamp is None else stamp - self.stamp
        self.stamp = stamp
        self.fuse(
            np.ascontiguousarray(points, dtype=np.float32),
            len(points),
            np.ascontiguousarray(origin, dtype=np.float32),
            *(lower * self.resolution),
            self.resolution,
            self.width,
            delta,
            self.layers,
            self.sums
        )

    def sample(self, xy, root_height):
        terrain = self.inpaint(np.where(self.layers[2] >= 0.5, self.layers[0], np.nan))
        coordinates = (xy - self.lower * self.resolution) / self.resolution - 0.5
        nearest = np.rint(coordinates)
        coordinates = np.where(abs(coordinates - nearest) <= 1e-9, nearest, coordinates)
        limit = self.width - 1
        inside = ((coordinates >= 0) & (coordinates <= limit)).all(axis=1)
        coordinates = np.clip(coordinates, 0, limit)
        lower = coordinates.astype(np.intp)
        x0, y0 = lower.T
        x1, y1 = np.minimum(lower + 1, limit).T
        fx, fy = (coordinates - lower).T
        weights = np.column_stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy))
        samples = terrain[np.column_stack((y0, y0, y1, y1)), np.column_stack((x0, x1, x0, x1))]
        known = np.isfinite(samples)
        valid = inside & (known | (weights == 0)).all(axis=1)
        surface = np.sum(np.where(known, samples, 0) * weights, axis=1)
        heights = np.where(valid, np.clip(surface - root_height, -5.0, 5.0), np.nan).astype(np.float32)
        missing, valid_ids = np.flatnonzero(~valid), np.flatnonzero(valid)
        if missing.size and valid_ids.size:
            dx = missing[:, None] // 11 - valid_ids // 11
            dy = missing[:, None] % 11 - valid_ids % 11
            heights[missing] = heights[valid_ids[np.argmin(dx * dx + dy * dy, axis=1)]]
        return heights
