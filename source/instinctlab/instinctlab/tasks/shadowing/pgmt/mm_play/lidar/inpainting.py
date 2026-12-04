import math
import numpy as np


class Inpainting:
    def __init__(self):
        import cv2 as cv

        self.cv = cv
        self.method = cv.INPAINT_TELEA
        self.max_hole_area = 192
        self.radius = 1.0

    def __call__(self, elevation):
        valid = np.isfinite(elevation)
        if valid.all() or not valid.any():
            return elevation

        cv = self.cv
        invalid = (~valid).astype(np.uint8)
        count, labels, stats, _ = cv.connectedComponentsWithStatsWithAlgorithm(invalid, 4, cv.CV_32S, cv.CCL_WU)
        height, width = elevation.shape
        left, top, hole_width, hole_height, area = stats.T
        keep = np.arange(count) != 0
        keep &= area <= self.max_hole_area
        keep &= (left > 0) & (top > 0) & (left + hole_width < width) & (top + hole_height < height)
        holes = np.flatnonzero(keep)
        if not holes.size:
            return elevation

        output = elevation.copy()
        observed = elevation[valid]
        low, high = float(observed.min()), float(observed.max())
        span = high - low
        if span <= 1e-6:
            output[keep[labels]] = high
            return output

        scaled = np.zeros_like(invalid)
        scaled[valid] = np.clip((observed - low) * (255.0 / span), 0, 255).astype(np.uint8)
        margin = math.ceil(self.radius) + 1
        for label in holes:
            x, y, w, h, _ = stats[label].tolist()
            window = np.s_[
                max(0, y - margin) : min(height, y + h + margin), max(0, x - margin) : min(width, x + w + margin)
            ]
            filled = cv.inpaint(scaled[window], invalid[window], self.radius, self.method)
            own = labels[window] == label
            output[window][own] = filled[own].astype(np.float32) * (span / 255.0) + low
        return output
