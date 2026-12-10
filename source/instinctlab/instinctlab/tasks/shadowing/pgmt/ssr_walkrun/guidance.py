"""Learn real future contacts; differentiate Gaussian support expectations in SM."""

import torch
import torch.distributed as dist
from torch import nn

from isaaclab.utils.math import matrix_from_quat, yaw_quat

from instinctlab.tasks.shadowing.pgmt.supermimic.distributed import world_size
from instinctlab.tasks.shadowing.pgmt.tensor_math import quat_apply_inverse, yaw_angle

from .model import ContactPredictor, PredictorCfg
from .support import soft_stance_deficiency


class OnlineFootholdGuidance(nn.Module):
    def __init__(self, rewards, sole_grid, cfg, seed):
        super().__init__()
        self.rewards, self.cfg = rewards, cfg
        # Old checkpoint dictionaries retain their original hard reward contract.
        self.stance_mode = cfg.get("stance_mode", "hard")
        if self.stance_mode not in ("hard", "soft_height"):
            raise ValueError(f"Unknown SSR stance mode: {self.stance_mode}")
        if self.stance_mode == "soft_height" and (cfg["stance_height_scale"] <= 0 or cfg["stance_boundary_scale"] <= 0):
            raise ValueError("SSR stance smoothing scales must be positive")
        # CUDA Graph capture cannot materialize a Python index list on device.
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
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg["learning_rate"])

    def nearest_heights(self, xy):
        field = self.rewards.heightfield
        uv = ((xy - field.origin) / field.resolution).round().long()
        x, y = uv.unbind(-1)
        ny, nx = field.heights.shape[-2:]
        valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        heights = field.heights[0, 0, y.clamp(0, ny - 1), x.clamp(0, nx - 1)]
        return heights, valid

    def expected_deficiency(self, world_mean, std, heading):
        """Fixed-grid support labels; only Gaussian weights carry position/std gradients."""
        field = self.rewards.heightfield
        base = ((world_mean.detach() - field.origin) / field.resolution).floor()
        candidates = field.origin + (base[:, :, None] + self.cells) * field.resolution
        distance = candidates - world_mean[:, :, None]
        logits = -distance.square().sum(-1) / (2 * std[:, :, None].square())
        edge = (self.cfg["gaussian_radius_cells"] - distance.abs() / field.resolution).clamp(0, 1)
        taper = (edge.square() * (3 - 2 * edge)).prod(-1)
        weights = (logits - logits.amax(-1, keepdim=True)).exp() * taper
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        with torch.no_grad():
            offsets = self.sole_grid[..., :2] - self.sole_center[:, None, :2]
            offsets = torch.einsum("nij,fkj->nfki", heading[:, :2, :2], offsets)
            xy = candidates[:, :, :, None] + offsets[:, :, None]
            height, valid = self.nearest_heights(xy)
            highest = torch.where(valid, height, -torch.inf).amax(-1, keepdim=True)
            supported = valid & (highest - height < self.cfg["height_tolerance"])
            deficiency = 1 - supported.float().mean(-1)
        return (weights * deficiency).sum(-1)

    def score(self, features, state, next_bodies, contact, family):
        mean, std = self.model(features)
        heading = matrix_from_quat(yaw_quat(state[:, 3:7]))
        world = state[:, None, :2] + torch.einsum("nij,nfj->nfi", heading[:, :2, :2], mean)
        swing = self.expected_deficiency(world, std, heading)
        points = next_bodies[0][:, self.feet, None] + torch.einsum(
            "nfij,fkj->nfki", next_bodies[1][:, self.feet], self.sole_grid
        )
        if self.stance_mode == "soft_height":
            stance = soft_stance_deficiency(
                points, self.rewards.heightfield, self.cfg["stance_height_scale"], self.cfg["stance_boundary_scale"]
            )
        else:
            height, valid = self.nearest_heights(points[..., :2])
            stance = 1 - (valid & ((points[..., 2] - height).abs() < self.cfg["height_tolerance"])).float().mean(-1)
        gate = contact.detach()
        rho = gate * stance + (1 - gate) * swing
        score = torch.exp(-rho.sum(-1).square() / self.cfg["reward_variance"])
        # PGMT's canonical terrain family 1 is slope; preserve the paper's slope exception.
        score = torch.where(family == 1, torch.ones_like(score), score)
        return self.active * self.cfg["weight"] * self.rewards.dt * score

    def fit(self, x, target, valid, holdout, generator):
        distributed = world_size() > 1
        train = (~holdout)[None].expand(x.shape[:2]) & valid.any(-1)
        val = holdout[None].expand(x.shape[:2]) & valid.any(-1)
        counts = torch.stack((train.sum(), val.sum()))
        if distributed:
            dist.all_reduce(counts)
        train_count, val_count = counts.tolist()
        if train_count < 256 or val_count < 32:
            self.metrics = {"SSR/active": float(self.active), "SSR/train_samples": float(train_count)}
            return
        tx, ty, tv = x[train], target[train], valid[train]
        vx, vy, vv = x[val], target[val], valid[val]
        if not self.normalized:
            self._set_normalization(tx, train_count, distributed)
            self.normalized = True
        self.model.train().requires_grad_(True)
        params = list(self.model.parameters())
        try:
            for _ in range(self.cfg["updates_per_refresh"]):
                size = self.cfg["batch_size"] if len(tx) else 0
                ids = torch.randint(max(len(tx), 1), (size,), device=x.device, generator=generator)
                mask = tv[ids]
                valid_count = mask.sum()
                if distributed:
                    dist.all_reduce(valid_count)
                loss = self.model.nll(tx[ids], ty[ids], mask, valid_count=valid_count)
                global_loss = loss.detach().clone() if distributed else loss.detach()
                if distributed:
                    dist.all_reduce(global_loss)
                if not torch.isfinite(global_loss):
                    raise FloatingPointError("Nonfinite real-contact prediction loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if distributed:
                    # Each rank already divides by the global valid-foot count. Sum the gradients before clipping.
                    gradients = torch.nn.utils.parameters_to_vector([p.grad for p in params])
                    dist.all_reduce(gradients)
                    for p, gradient in zip(params, gradients.split([p.numel() for p in params]), strict=True):
                        p.grad.copy_(gradient.view_as(p))
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                self.optimizer.step()
                self.updates += 1
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.eval().requires_grad_(False)
        with torch.no_grad():
            ids = torch.randperm(len(vx), device=x.device, generator=generator)[:2048]
            mean, std = self.model(vx[ids])
            mask = vv[ids]
            error_sum = ((mean - vy[ids]).norm(dim=-1) * mask).sum()
            totals = torch.stack((error_sum, std.sum(), mask.sum(), std.new_tensor(std.numel())))
            if distributed:
                dist.all_reduce(totals)
            error = totals[0] / totals[2].clamp_min(1)
            self.active.fill_(
                float(self.updates >= self.cfg["min_updates"] and error < self.cfg["max_validation_error"])
            )
            self.metrics = {
                "SSR/active": float(self.active),
                "SSR/train_samples": float(train_count),
                "SSR/validation_samples": float(val_count),
                "SSR/validation_distance_m": float(error),
                "SSR/predicted_std_m": float(totals[1] / totals[3].clamp_min(1)),
                "SSR/nll": float(global_loss),
                "SSR/predictor_updates": self.updates,
            }

    def _set_normalization(self, samples, count, distributed):
        if distributed:
            if len(samples):
                variance, mean = torch.var_mean(samples, dim=0, unbiased=False)
                sums = torch.stack((mean, variance + mean.square())) * len(samples)
            else:
                sums = samples.new_zeros((2, samples.shape[-1]))
            dist.all_reduce(sums)
            mean, second_moment = sums / count
            std = (second_moment - mean.square()).clamp_min(0).sqrt()
        else:
            mean, std = samples.mean(0), samples.std(0, unbiased=False)
        self.model.input_mean.copy_(mean)
        self.model.input_std.copy_(std.clamp_min(0.01))
