"""SuperMimic return sampling conditioned on the assigned PGMT terrain and level."""

import math
import torch

from .reset_sampling import ReturnSampler, ReturnSamplerCfg

FPS = 50
FUTURE = 11


class TerrainReturnSampler(ReturnSampler):
    """One return table per named terrain and level, shared across duplicate columns."""

    def __init__(self, lengths, columns, levels, num_envs, max_step_reward, cfg=None, *, families=None):
        device = lengths.device
        names = list(dict.fromkeys(columns))
        if not names or levels < 1 or max_step_reward <= 0 or (lengths <= FUTURE).any():
            raise ValueError("Expected generated terrain, positive reward ceiling and motions longer than 11 frames")
        self.rows = len(names) * levels
        self.column_offsets = torch.tensor([names.index(name) * levels for name in columns], device=device)

        # Restart the one-second grid at each file boundary. Keep short final bins.
        valid = lengths - FUTURE
        sizes = (valid + FPS - 1) // FPS
        self.width = int(sizes.sum())
        self.bin_motion = torch.arange(len(lengths), device=device).repeat_interleave(sizes)
        self.first_bin = sizes.cumsum(0) - sizes
        self.bin_start = (torch.arange(self.width, device=device) - self.first_bin[self.bin_motion]) * FPS
        self.bin_size = (valid[self.bin_motion] - self.bin_start).clamp_max(FPS)
        self.last_start = valid - 1
        # Encode (row, source frame) as one index for the upstream return estimator.
        # The unused tail lets the bootstrap look one frame ahead without changing files.
        self.frames_per_row = int(lengths.sum())
        self.file_start = lengths.cumsum(0) - lengths
        motion = torch.arange(len(lengths), device=device).repeat_interleave(lengths)
        local = torch.arange(self.frames_per_row, device=device) - self.file_start[motion]
        self.frame_bin = self.first_bin[motion] + torch.minimum(local, self.last_start[motion]) // FPS
        super().__init__(
            cfg or ReturnSamplerCfg(),
            self.rows * self.width,
            self.rows * self.frames_per_row,
            num_envs,
            max_step_reward,
            device,
        )
        self.row_ids = torch.arange(self.rows, device=device, dtype=torch.float64)[:, None]
        self.neighbors = None
        if families is not None:
            # Same family only. A different direction or an adjacent level supplies a prior,
            # never a replacement for sufficiently many local observations.
            family_ids = torch.tensor([families[columns.index(name)] for name in names], device=device)
            family = family_ids.repeat_interleave(levels)
            level = torch.arange(self.rows, device=device) % levels
            distance = (level[:, None] - level).abs()
            self.neighbors = (family[:, None] == family) * (2 - distance).clamp_min(0).float() * 0.5
            self.neighbors.fill_diagonal_(0)
            # Each file carries the same mass, including a proportional last partial bin.
            self.base = self.bin_size.double() / valid[self.bin_motion] / len(lengths)
            self.base_cdf = self.base.cumsum(0)
            self.base_cdf[-1] = 1
        self._build_cdf()

    def encode(self, columns, levels, motion, frame):
        row = self.column_offsets[columns] + levels
        return row * self.frames_per_row + self.file_start[motion] + torch.minimum(frame, self.last_start[motion])

    def _bins(self, frames):
        return (frames // self.frames_per_row) * self.width + self.frame_bin[frames % self.frames_per_row]

    def _clip_end_value(self):
        means = self.value.view(self.rows, self.width).mean(1)
        return means[self._frames // self.frames_per_row]

    def _distribution(self):
        return self._build_cdf(update=True)

    def _robust_priority(self, values, counts):
        # Compare to other measured bins on this tile. Unseen bins stay neutral.
        seen = counts > 0
        center = (values * seen).sum(1, keepdim=True) / seen.sum(1, keepdim=True).clamp_min(1)
        deficit = ((center - values) * (self.cfg.steepness / self.v_max)).clamp(0, math.log(16))
        evidence = counts * deficit
        # Four pseudo-visits let a repeatable failure outweigh an isolated fall.
        prior = (self.neighbors @ evidence) / (4 + self.neighbors @ counts)
        return ((evidence + 4 * prior) / (counts + 4)).exp()

    def _build_cdf(self, update=False):
        cfg = self.cfg
        values = self.value.view(self.rows, self.width)
        counts = self.count.view_as(values)
        effort = self.effort.view_as(values)
        visited = counts.amax(1, keepdim=True) > 0
        if self.neighbors is None:
            focus = torch.softmax(-cfg.steepness * values / self.v_max, dim=1).double()
        else:
            focus = self._robust_priority(values, counts).double()
        if update:
            effort.add_(focus.square() * visited)
        self.ready = visited.squeeze(1)
        keep = effort
        if self.neighbors is not None:
            # RMS priority retains historical difficulty with the same 16x bound.
            focus = focus * self.base
            keep = effort.sqrt() * self.base
        focus = focus / focus.sum(1, keepdim=True)
        keep = keep / keep.sum(1, keepdim=True).clamp_min(1e-30)
        weights = (1 - cfg.explore - cfg.keep) * focus + cfg.keep * keep
        if self.neighbors is not None:
            # Leave neutral targets in place, including all bins on a cold row.
            self.anticipate = weights > (1 - cfg.explore) * self.base * (1 + 1e-6)
        # Pack row CDFs into [row, row+1] for one GPU search without a [resets, bins] gather.
        cdf = weights.cumsum(1)
        self.cdf = (self.row_ids + cdf / cdf[:, -1:]).flatten()
        return self.cdf

    def sample(self, columns, levels):
        row = self.column_offsets[columns] + levels
        device = row.device
        explore = (torch.rand(row.shape, device=device) < self.cfg.explore) | ~self.ready[row]
        query = row.double() + torch.rand(row.shape, device=device)
        target = torch.searchsorted(self.cdf, query, right=True) - row * self.width
        if self.neighbors is None:
            uniform = torch.randint(self.width, row.shape, device=device)
        else:
            uniform = torch.searchsorted(self.base_cdf, torch.rand(row.shape, device=device), right=True)
        bins = torch.where(explore, uniform, target)
        if self.neighbors is not None:
            explore = explore | ~self.anticipate[row, bins]
        frame = self.bin_start[bins] + (torch.rand(row.shape, device=device) * self.bin_size[bins]).long()
        # Shift only focused/retained targets. Exploration still reaches the end of every clip.
        # Short prefixes use the available range instead of piling up starts at frame zero.
        span = (frame - FPS + 1).clamp(1, 2 * FPS + 1)
        lead = FPS + (torch.rand(row.shape, device=device) * span).long()
        return self.bin_motion[bins], torch.where(explore, frame, (frame - lead).clamp_min(0))

    def reset_window(self):
        """A forced environment reset interrupts all partial returns."""
        self._step = 0

    def state_dict(self):
        return dict(rsi_value=self.value, rsi_count=self.count, rsi_effort=self.effort)

    def load_state_dict(self, state):
        for key, tensor in self.state_dict().items():
            tensor.copy_(state[key])
        self.reset_window()
        self._build_cdf()
