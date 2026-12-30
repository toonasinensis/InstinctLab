"""From-scratch T6 augmentation schedules. Only the collection side owns Ada state."""

import torch
import torch.distributed as dist

NOMINAL_RAMP = 5000
INTERVAL = 250
# (probability per thousand exposures, area cap in percent). L0 is a temporary rest.
LEVELS = [(0, 15)] + [(10 * p, a) for p, a in [(10, 15), (20, 25), (30, 35), (35, 40), (40, 45)] for _ in range(2)]


def pack(nominal, rate, cap):
    # Negative int32 tags scratch rows. Positive v2 codes retain their original meaning.
    return -(1 + nominal + 8192 * (rate + 512 * cap))


def clock(mode, update, preflight):
    if not preflight:
        return update
    return min(50000, update * 50000 // 60) if mode == "r1-cl" else 50000


def schedule(mode, update):
    """Return one immutable replay code per newly started episode."""
    nominal = min(update, NOMINAL_RAMP)
    if mode == "r1-cl":
        rate = min(400, max(0, (update - 5000) // 50))
        cap = 15 + min(30, max(0, (update - 5000) * 30 // 20000))
    else:
        rate = {"r0-n": 0, "r1-lite": 200, "r1": 400}[mode]
        cap = 45
    return pack(nominal, rate, cap)


class AdaptiveMask:
    """Compare randomized arms inside a spawn stratum. Never steer the terrain sampler."""

    def __init__(self, strata, n, device, preflight=False):
        self.motions = strata.shape[2]
        self.levels = strata.shape[1]
        if self.levels != 10:
            raise ValueError("Ada requires the ten PGMT terrain levels")
        cells = strata.numel()
        self.codes = torch.tensor([pack(NOMINAL_RAMP, *v) for v in LEVELS], device=device, dtype=torch.int32)
        cell = torch.arange(cells, device=device) // self.motions
        tier = cell % self.levels
        self.bands = cell // self.levels * 3 + (tier >= 4).long() + (tier >= 7).long()
        self.level = torch.full((strata.shape[0] * 3,), 5 if preflight else 1, device=device, dtype=torch.long)
        # One row per (cell, assignment), columns are completed and successful episodes.
        self.pending = torch.zeros(cells, 2, 2, device=device)
        self.history = torch.zeros_like(self.pending)
        self.owner = torch.zeros(n, device=device, dtype=torch.long)
        self.valid = torch.zeros(n, device=device, dtype=torch.bool)
        self.preflight = preflight

    def begin(self, reset, record, update):
        # Pin the spawn cell even when the robot subsequently steps onto an adjacent tile.
        cell = (record["family"] * self.levels + record["level"]) * self.motions + record["motion"]
        self.owner.copy_(torch.where(reset, 2 * cell, self.owner))
        enabled = self.preflight or update >= NOMINAL_RAMP
        self.valid.masked_fill_(reset, enabled)
        if not enabled:
            return schedule("r0-n", update)
        return self.codes[self.level[self.bands[cell]]]

    def assign(self, group, fresh, control):
        # The kernel draws the control coin from the episode key, independently of Nominal.
        self.owner[group] += (fresh & ~control).long()

    def record(self, completed, success):
        done = completed & self.valid
        pair = torch.stack((done, done & success), 1).float()
        self.pending.view(-1, 2).index_add_(0, self.owner, pair)

    def terminal(self, manager, command):
        # A staggered first timeout alone is not a task outcome.
        complete = manager.get_term("time_out").bool() | manager.get_term("motion_end").bool()
        failed = manager.terminated.bool()
        terrain = command.terrain
        moved = (terrain.off_platform_steps > command.cfg.curriculum_off_platform_steps) | (terrain.family == 0)
        self.record(complete | failed, complete & ~failed & ~terrain.outside.bool() & moved)

    def adjust(self):
        # Reduce only the local increment. Old history is already identical across ranks.
        if dist.is_initialized():
            dist.all_reduce(self.pending)
        self.history.mul_(0.75).add_(self.pending)
        self.pending.zero_()
        n, wins = self.history.unbind(-1)
        # Standardize both success rates to the same exact (family, tier, motion) mix.
        w = n.amin(1)
        weighted = torch.cat((w[:, None], wins / n.clamp_min(1e-6) * w[:, None]), 1)
        # A fixed reduction order avoids atomics on fractional history near decision thresholds.
        by_tier = weighted.reshape(-1, self.levels, self.motions, 3).sum(2)
        pooled = torch.stack([part.sum(1) for part in by_tier.split((4, 3, 3), dim=1)], 1).flatten(0, 1)
        support = pooled[:, 0]
        clean, treated = (pooled[:, 1:] / support[:, None].clamp_min(1e-6)).unbind(1)
        gap = clean - treated
        enough = support >= (1 if self.preflight else 128)
        up = enough & (clean >= 0.65) & (gap <= 0.03)
        down = enough & (gap >= 0.08)
        prior = self.level
        # At zero neither arm has a mask. Retry L1 after one interval, never get stuck.
        self.level = torch.where(prior == 0, 1, (prior + up.long() - down.long()).clamp(0, 10))
        changed = self.level != prior
        self.valid.logical_and_(~changed[self.bands[self.owner // 2]])
        self.history.masked_fill_(changed[self.bands][:, None, None], 0)
        return {
            "HOI/ada_level": self.level.float().mean(),
            "HOI/ada_support": support.sum(),
            **{f"HOI/ada_band_{i}": v.float() for i, v in enumerate(self.level.unbind())},
            "HOI/ada_supported": enough.float().sum(),
            "HOI/ada_up": (self.level > prior).float().sum(),
            "HOI/ada_down": (self.level < prior).float().sum(),
            "HOI/ada_control_sr": (clean * enough).sum() / enough.sum().clamp_min(1),
            "HOI/ada_treated_sr": (treated * enough).sum() / enough.sum().clamp_min(1),
            "HOI/ada_gap": (gap * enough).sum() / enough.sum().clamp_min(1),
        }

    def state_dict(self):
        return dict(level=self.level, history=self.history, pending=self.pending)

    def load_state_dict(self, state):
        for key, dest in self.state_dict().items():
            value = state[key]
            if value.shape != dest.shape or value.dtype != dest.dtype:
                raise ValueError(f"Bad Ada checkpoint field: {key}")
            if not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"Invalid Ada checkpoint field: {key}")
            dest.copy_(value)
        if not ((self.level >= 0) & (self.level <= 10)).all():
            raise ValueError("Invalid Ada levels")
        self.owner.zero_()
        self.valid.zero_()
