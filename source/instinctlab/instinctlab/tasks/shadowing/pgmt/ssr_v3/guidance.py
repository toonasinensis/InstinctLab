import math
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from isaaclab.utils.math import matrix_from_quat, yaw_quat

from instinctlab.tasks.shadowing.pgmt.tensor_math import quat_apply_inverse, yaw_angle

from ..supermimic.utils.pgmt_terrain import TERRAIN_FAMILIES
from .model import ContactPredictor, PredictorCfg


class GuidanceV3(nn.Module):
    def __init__(self, rewards, sole_grid, cfg, seed, support):
        super().__init__()
        self.rewards, self.cfg = rewards, cfg
        self.register_buffer("feet", torch.as_tensor(rewards.command.foot_ids, device=sole_grid.device))
        self.register_buffer("sole_grid", sole_grid.detach().clone())
        self.register_buffer("sole_center", sole_grid.mean(1))
        self.register_buffer("active", sole_grid.new_zeros(()))
        self.model = None
        self.optimizer = None
        self.updates, self.normalized, self.metrics = 0, False, {}
        self.seed = seed
        cells = torch.arange(-cfg["gaussian_radius_cells"], cfg["gaussian_radius_cells"] + 1, device=sole_grid.device)
        self.register_buffer("cells", torch.stack(torch.meshgrid(cells, cells, indexing="ij"), -1).flatten(0, 1))

        self.support = support
        self.register_buffer("diag", sole_grid.new_zeros(len(TERRAIN_FAMILIES), 5))
        r = cfg["stance_radius_cells"]
        cells = torch.arange(-r, r + 1, device=sole_grid.device)
        self.register_buffer("stance_cells", torch.stack(torch.meshgrid(cells, cells, indexing="ij"), -1).flatten(0, 1))
        self.register_buffer("support_table", self.build_support_table(cfg["yaw_bins"]))

    def centers(self, bodies):
        return bodies[0][:, self.feet] + torch.einsum("nfij,fj->nfi", bodies[1][:, self.feet], self.sole_center)

    def features(self, state, action, previous, context, ids, bodies=None):
        bodies = self.rewards.bodies(state, ids) if bodies is None else bodies
        q = yaw_quat(state[:, 3:7])
        feet = self.centers(bodies) - state[:, None, :3]
        local = quat_apply_inverse(q[:, None].expand(-1, 2, -1), feet)
        velocity = quat_apply_inverse(q[:, None].expand(-1, 2, -1), bodies[2][:, self.feet])
        heights, _ = self.rewards.heightfield.local(state[:, :3], yaw_angle(state[:, 3:7]))
        rotation = matrix_from_quat(state[:, 3:7])
        return torch.cat(
            (
                rotation[:, 2],
                quat_apply_inverse(q, state[:, 7:10]),
                quat_apply_inverse(q, state[:, 10:13]),
                state[:, 13:],
                local.flatten(1),
                velocity.flatten(1),
                heights,
                context["ref_q"],
                context["ref_qd"],
                context["ref_velocity"],
                previous,
                action,
            ),
            -1,
        )

    def initialize(self, input_dim, device):
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(self.seed)
            self.model = ContactPredictor(PredictorCfg(input_dim)).to(device).requires_grad_(False)
        self.model.eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg["learning_rate"])

    @torch.no_grad()
    def build_support_table(self, bins):
        """uint8 [feet, bins, ny, nx]: footprint cells within tolerance of the highest cell under it.

        Exact for the sampled footprint at each yaw bin; one lookup per candidate cell
        replaces one lookup per (cell, sole sample).
        """
        h = self.support.heights[0, 0]
        res = self.support.resolution
        offsets = self.sole_grid[..., :2] - self.sole_center[:, None, :2]
        count = offsets.shape[1]
        if not 0 < count < 256:
            raise ValueError("uint8 support table needs 1..255 sole samples")
        pad = math.ceil(float(offsets.norm(dim=-1).max()) / res) + 1
        padded = F.pad(h[None, None], (pad, pad, pad, pad), value=-1e4)[0, 0]
        ny, nx = h.shape
        table = torch.empty(len(offsets), bins, ny, nx, dtype=torch.uint8, device=h.device)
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
                table[foot, k] = supported
        self.table_count = count
        return table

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
        args = (world_mean, sigma, yaw, cells, radius)
        if torch.is_grad_enabled():
            return checkpoint(self._footprint_deficiency, *args, use_reentrant=False, preserve_rng_state=False)
        return self._footprint_deficiency(*args)

    def _footprint_deficiency(self, world_mean, sigma, yaw, cells, radius):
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
        taper = smooth[..., 0] * smooth[..., 1]
        weights = (logits - logits.amax(-1, keepdim=True)).exp() * taper
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        with torch.no_grad():
            bins = self.support_table.shape[1]
            angle = yaw.detach() * (bins / (2 * math.pi))
            lower = angle.floor()
            frac = (angle - lower)[:, :, None]
            lo, hi = lower.long().remainder(bins), (lower.long() + 1).remainder(bins)
            ix, iy = index.long().unbind(-1)
            ny, nx = self.support_table.shape[-2:]
            valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            ix, iy = ix.clamp(0, nx - 1), iy.clamp(0, ny - 1)
            foot = torch.arange(world_mean.shape[1], device=ix.device)[None, :, None]
            a = self.support_table[foot, lo[:, :, None], iy, ix].float()
            b = self.support_table[foot, hi[:, :, None], iy, ix].float()
            support = (a * (1 - frac) + b * frac) / self.table_count
            deficiency = torch.where(valid, 1 - support, torch.ones_like(support))
        return (weights * deficiency).sum(-1)

    def foot_yaw(self, bodies):
        forward = bodies[1][:, self.feet, :2, 0]
        return torch.atan2(forward[..., 1], forward[..., 0])

    def sole_points(self, bodies):
        return bodies[0][:, self.feet, None] + torch.einsum("nfij,fkj->nfki", bodies[1][:, self.feet], self.sole_grid)

    def score(self, features, state, next_bodies, contact, family):
        mean, std = self.model(features)
        heading = matrix_from_quat(yaw_quat(state[:, 3:7]))
        world = state[:, None, :2] + torch.einsum("nij,nfj->nfi", heading[:, :2, :2], mean)
        swing = self.expected_deficiency(world, std, heading)
        centers = self.centers(next_bodies)[..., :2]
        smoothing = torch.full_like(centers[..., 0], self.cfg["swing_smoothing"])
        stance = self.footprint_deficiency(
            centers, smoothing, self.foot_yaw(next_bodies), self.stance_cells, self.cfg["stance_radius_cells"]
        )
        gate = contact.detach()
        rho = gate * stance + (1 - gate) * swing
        score = torch.exp(-rho.sum(-1).square() / self.cfg["reward_variance"])
        score = torch.where(family == TERRAIN_FAMILIES.index("slope"), torch.ones_like(score), score)
        return self.active * self.cfg["weight"] * self.rewards.dt * (score - 1)

    @torch.no_grad()
    def record_touchdowns(self, next_bodies, contact0, contact1, done, family):
        """Hard nearest-2.5cm support of the sole at real touchdowns (swing->stance, non-terminal)."""
        points = self.sole_points(next_bodies)
        height, valid = self.nearest_heights(points[..., :2])
        highest = torch.where(valid, height, -torch.inf).amax(-1, keepdim=True)
        ratio = (valid & (highest - height < self.cfg["height_tolerance"])).float().mean(-1)
        ratio_z = (valid & ((points[..., 2] - height).abs() < self.cfg["height_tolerance"])).float().mean(-1)
        event = (contact1 > 0.5) & (contact0 < 0.5) & ~done[:, None]
        for i in range(len(TERRAIN_FAMILIES)):
            mask = (event & (family == i)[:, None]).float()
            self.diag[i, 0] += (ratio * mask).sum()
            self.diag[i, 1] += ((ratio >= 0.75).float() * mask).sum()
            self.diag[i, 2] += mask.sum()
            self.diag[i, 3] += (ratio_z * mask).sum()
            self.diag[i, 4] += ((ratio_z >= 0.75).float() * mask).sum()

    def take_touchdown_metrics(self):
        out = {}
        for name, (support, safe, count, support_z, safe_z) in zip(TERRAIN_FAMILIES, self.diag.tolist()):
            if count > 0:
                out[f"Foothold/{name}_support"] = support / count
                out[f"Foothold/{name}_safe75"] = safe / count
                out[f"Foothold/{name}_touchdowns"] = count
                out[f"Foothold/{name}_support_z"] = support_z / count
                out[f"Foothold/{name}_safe75_z"] = safe_z / count
        self.diag.zero_()
        return out

    def fit(self, x, target, valid, holdout, generator):
        train = (~holdout)[None].expand(x.shape[:2]) & valid.any(-1)
        val = holdout[None].expand(x.shape[:2]) & valid.any(-1)
        if int(train.sum()) < 256 or int(val.sum()) < 32:
            self.metrics = {"SSR/active": float(self.active), "SSR/train_samples": float(train.sum())}
            return
        tx, ty, tv = x[train], target[train], valid[train]
        vx, vy, vv = x[val], target[val], valid[val]
        if not self.normalized:
            self.model.input_mean.copy_(tx.mean(0))
            self.model.input_std.copy_(tx.std(0, unbiased=False).clamp_min(0.01))
            self.normalized = True
        self.model.train().requires_grad_(True)
        try:
            for _ in range(self.cfg["updates_per_refresh"]):
                ids = torch.randint(len(tx), (self.cfg["batch_size"],), device=x.device, generator=generator)
                loss = self.model.nll(tx[ids], ty[ids], tv[ids])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite real-contact prediction loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.updates += 1
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.eval().requires_grad_(False)
        with torch.no_grad():
            ids = torch.randperm(len(vx), device=x.device, generator=generator)[:2048]
            mean, std = self.model(vx[ids])
            mask = vv[ids]
            error = ((mean - vy[ids]).norm(dim=-1) * mask).sum() / mask.sum().clamp_min(1)
            self.active.fill_(
                float(self.updates >= self.cfg["min_updates"] and error < self.cfg["max_validation_error"])
            )
            self.metrics = {
                "SSR/active": float(self.active),
                "SSR/train_samples": float(train.sum()),
                "SSR/validation_samples": float(val.sum()),
                "SSR/validation_distance_m": float(error),
                "SSR/predicted_std_m": float(std.mean()),
                "SSR/nll": float(loss),
                "SSR/predictor_updates": self.updates,
            }
