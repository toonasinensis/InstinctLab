"""SSR v3 for PGMT: penalty form, 2.5cm support raster, smoothed Gaussian footprint for swing and stance.

Same online predictor, labels and gating as ``ssr_walkrun``; only the reward geometry
and form change (ported from the Roban ``ssr_online_v016`` v3 that improved footholds).
"""

import math
import torch
import torch.nn.functional as F

from instinctlab.tasks.shadowing.pgmt.ssr_walkrun.guidance import OnlineFootholdGuidance

FAMILIES = {"flat": 0, "slope": 1, "stairs": 2, "boxes": 3, "rough": 4, "stepping_stones": 5}
SUPPORT_TILE_SIZE = 16


def _lookup_support(headers, tiles, foot, yaw_bin, y, x):
    size = SUPPORT_TILE_SIZE
    header = headers[foot, yaw_bin, y // size, x // size]
    # Negative headers encode a uniform tile; tile zero is a safe dummy for those positions.
    value = tiles[header.long().clamp_min(0), (y % size) * size + x % size]
    return torch.where(header >= 0, value, -1 - header)


class GuidanceV3(OnlineFootholdGuidance):
    def __init__(self, rewards, sole_grid, cfg, seed, support, *, compile_support_lookup=False):
        super().__init__(rewards, sole_grid, cfg, seed)
        # Fine raster baked from the same terrain context; the 5cm policy/WM raster is unchanged.
        self.support = support
        # Per family: terrain support sum, terrain safe75, touchdowns, sole-height (Loco-style) support sum, its safe75.
        self.register_buffer("diag", sole_grid.new_zeros(len(FAMILIES), 5))
        r = cfg["stance_radius_cells"]
        cells = torch.arange(-r, r + 1, device=sole_grid.device)
        self.register_buffer("stance_cells", torch.stack(torch.meshgrid(cells, cells, indexing="ij"), -1).flatten(0, 1))
        headers, tiles = self.build_support_table(cfg["yaw_bins"])
        self.register_buffer("support_headers", headers)
        self.register_buffer("support_tiles", tiles)
        self._lookup_support = _lookup_support
        if compile_support_lookup and sole_grid.is_cuda:
            # Fuse only integer indexing. Reward arithmetic and its backward stay on the original path.
            self._lookup_support = torch.compile(_lookup_support, fullgraph=True, options={"triton.cudagraphs": False})

    @torch.no_grad()
    def build_support_table(self, bins):
        """Pack exact support counts into uint8 tiles and encode uniform tiles in the index."""
        h = self.support.heights[0, 0]
        res = self.support.resolution
        offsets = self.sole_grid[..., :2] - self.sole_center[:, None, :2]
        count = offsets.shape[1]
        if not 0 < count < 256:
            raise ValueError("uint8 support table needs 1..255 sole samples")
        pad = math.ceil(float(offsets.norm(dim=-1).max()) / res) + 1
        padded = F.pad(h[None, None], (pad, pad, pad, pad), value=-1e4)[0, 0]
        ny, nx = h.shape
        size = SUPPORT_TILE_SIZE
        pad_y, pad_x = -ny % size, -nx % size
        tiles_y, tiles_x = (ny + pad_y) // size, (nx + pad_x) // size
        headers = torch.empty(len(offsets), bins, tiles_y, tiles_x, dtype=torch.int32, device=h.device)
        payload = [torch.zeros(1, size**2, dtype=torch.uint8, device=h.device)]
        next_tile = 1
        for foot in range(len(offsets)):
            for k in range(bins):
                a = 2 * math.pi * k / bins
                c, s = math.cos(a), math.sin(a)
                rot = offsets[foot] @ h.new_tensor([[c, s], [-s, c]])
                shifts = (rot / res).round().long().tolist()
                patch = lambda dx, dy: padded[pad + dy : pad + dy + ny, pad + dx : pad + dx + nx]
                top = torch.full_like(h, -1e4)
                for dx, dy in shifts:
                    top = torch.maximum(top, patch(dx, dy))
                supported = torch.zeros_like(h, dtype=torch.uint8)
                for dx, dy in shifts:
                    p = patch(dx, dy)
                    supported += ((top - p < self.cfg["height_tolerance"]) & (p > -1e3)).to(torch.uint8)
                plane = F.pad(supported, (0, pad_x, 0, pad_y))
                tiled = plane.reshape(tiles_y, size, tiles_x, size).permute(0, 2, 1, 3).reshape(-1, size**2)
                low, high = tiled.aminmax(dim=-1)
                mixed = (low != high).nonzero().flatten()
                codes = -1 - low.int()
                codes[mixed] = torch.arange(next_tile, next_tile + len(mixed), device=h.device, dtype=torch.int32)
                payload.append(tiled[mixed])
                headers[foot, k] = codes.reshape(tiles_y, tiles_x)
                next_tile += len(mixed)
        self.table_count = count
        return headers, torch.cat(payload)

    def nearest_heights(self, xy):
        field = self.support
        uv = ((xy - field.origin) / field.resolution).round().long()
        x, y = uv.unbind(-1)
        ny, nx = field.heights.shape[-2:]
        valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        return field.heights[0, 0, y.clamp(0, ny - 1), x.clamp(0, nx - 1)], valid

    def expected_deficiency(self, world_mean, std, heading):
        """Swing: predicted landing, base heading for the footprint orientation."""
        sigma = (std.square() + self.cfg["swing_smoothing"] ** 2).sqrt()
        yaw = torch.atan2(heading[:, 1, 0], heading[:, 0, 0])[:, None].expand(-1, world_mean.shape[1])
        return self.footprint_deficiency(world_mean, sigma, yaw, self.cells, self.cfg["gaussian_radius_cells"])

    def footprint_deficiency(self, world_mean, sigma, yaw, cells, radius):
        """Terrain-only edge measure from the precomputed table, yaw linearly interpolated.

        Independent of foot pitch (heel strike on flat ground is fully supported). Only the
        Gaussian weights carry XY/sigma gradients; the table is a fixed-grid constant.
        """
        field = self.support
        base = ((world_mean.detach() - field.origin) / field.resolution).floor()
        index = base[:, :, None] + cells
        distance = field.origin + index * field.resolution - world_mean[:, :, None]
        logits = -distance.square().sum(-1) / (2 * sigma[:, :, None].square())
        edge = (radius - distance.abs() / field.resolution).clamp(0, 1)
        smooth = edge.square() * (3 - 2 * edge)
        # Explicit x*y product: prod()'s backward checks for zeros on the host, which breaks CUDA Graph capture.
        taper = smooth[..., 0] * smooth[..., 1]
        weights = (logits - logits.amax(-1, keepdim=True)).exp() * taper
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        with torch.no_grad():
            bins = self.support_headers.shape[1]
            angle = yaw.detach() * (bins / (2 * math.pi))
            lower = angle.floor()
            frac = (angle - lower)[:, :, None]
            lo, hi = lower.long().remainder(bins), (lower.long() + 1).remainder(bins)
            ix, iy = index.long().unbind(-1)
            ny, nx = field.heights.shape[-2:]
            valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            ix, iy = ix.clamp(0, nx - 1), iy.clamp(0, ny - 1)
            foot = torch.arange(world_mean.shape[1], device=ix.device)[None, :, None]
            a = self._lookup_support(self.support_headers, self.support_tiles, foot, lo[:, :, None], iy, ix).float()
            b = self._lookup_support(self.support_headers, self.support_tiles, foot, hi[:, :, None], iy, ix).float()
            support = (a * (1 - frac) + b * frac) / self.table_count
            deficiency = torch.where(valid, 1 - support, torch.ones_like(support))
        return (weights * deficiency).sum(-1)

    def foot_yaw(self, bodies):
        forward = bodies[1][:, self.feet, :2, 0]
        return torch.atan2(forward[..., 1], forward[..., 0])

    def sole_points(self, bodies):
        return bodies[0][:, self.feet, None] + torch.einsum("nfij,fkj->nfki", bodies[1][:, self.feet], self.sole_grid)

    def score(self, features, state, next_bodies, contact, family):
        from isaaclab.utils.math import matrix_from_quat, yaw_quat

        mean, std = self.model(features)
        heading = matrix_from_quat(yaw_quat(state[:, 3:7]))
        world = state[:, None, :2] + torch.einsum("nij,nfj->nfi", heading[:, :2, :2], mean)
        swing = self.expected_deficiency(world, std, heading)
        # Stance: actual sole centre/yaw, terrain-only footprint edge measure (no heel-strike penalty).
        centers = self.centers(next_bodies)[..., :2]
        smoothing = torch.full_like(centers[..., 0], self.cfg["swing_smoothing"])
        stance = self.footprint_deficiency(
            centers, smoothing, self.foot_yaw(next_bodies), self.stance_cells, self.cfg["stance_radius_cells"]
        )
        gate = contact.detach()
        rho = gate * stance + (1 - gate) * swing
        score = torch.exp(-rho.sum(-1).square() / self.cfg["reward_variance"])
        score = torch.where(family == FAMILIES["slope"], torch.ones_like(score), score)
        # Penalty form: perfect footholds and slopes give 0, so the term adds no survival bonus.
        return self.active * self.cfg["weight"] * self.rewards.dt * (score - 1)

    @torch.no_grad()
    def record_touchdowns(self, next_bodies, contact0, contact1, done, family):
        """Hard nearest-2.5cm support of the sole at real touchdowns (swing->stance, non-terminal)."""
        # Footprint support (terrain only): fraction of sole cells within tolerance of the highest
        # cell under the foot; < 1 means part of the sole hangs over an edge.
        points = self.sole_points(next_bodies)
        height, valid = self.nearest_heights(points[..., :2])
        highest = torch.where(valid, height, -torch.inf).amax(-1, keepdim=True)
        ratio = (valid & (highest - height < self.cfg["height_tolerance"])).float().mean(-1)
        # Loco ssr_online_v016 definition, for cross-task comparison: sole sample within tolerance of the ground.
        ratio_z = (valid & ((points[..., 2] - height).abs() < self.cfg["height_tolerance"])).float().mean(-1)
        event = (contact1 > 0.5) & (contact0 < 0.5) & ~done[:, None]
        for i in range(len(FAMILIES)):
            mask = (event & (family == i)[:, None]).float()
            self.diag[i, 0] += (ratio * mask).sum()
            self.diag[i, 1] += ((ratio >= 0.75).float() * mask).sum()
            self.diag[i, 2] += mask.sum()
            self.diag[i, 3] += (ratio_z * mask).sum()
            self.diag[i, 4] += ((ratio_z >= 0.75).float() * mask).sum()

    def take_touchdown_metrics(self):
        out = {}
        for name, (support, safe, count, support_z, safe_z) in zip(FAMILIES, self.diag.tolist()):
            if count > 0:
                out[f"Foothold/{name}_support"] = support / count
                out[f"Foothold/{name}_safe75"] = safe / count
                out[f"Foothold/{name}_touchdowns"] = count
                out[f"Foothold/{name}_support_z"] = support_z / count
                out[f"Foothold/{name}_safe75_z"] = safe_z / count
        self.diag.zero_()
        return out
