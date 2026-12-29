"""SuperMimic return sampling conditioned on the assigned PGMT terrain and level."""

import torch
import torch.distributed as dist

from .reset_sampling import ReturnSampler, ReturnSamplerCfg

FUTURE = 11


class TerrainReturnSampler(ReturnSampler):
    """One return table per named terrain and level, shared across duplicate columns."""

    def __init__(
        self, lengths, columns, levels, num_envs, max_step_reward, cfg=None, *, bin_frames=50, lead_frames=(50, 150)
    ):
        device = lengths.device
        self.lead_min, self.lead_max = lead_frames
        if bin_frames < 1 or not 0 <= self.lead_min <= self.lead_max:
            raise ValueError("Invalid return bin width or reset lead range")
        cfg = cfg or ReturnSamplerCfg()
        if min(cfg.horizon, cfg.memory) < 1 or min(cfg.explore, cfg.keep, cfg.steepness) < 0:
            raise ValueError("Invalid return sampler configuration")
        names = list(dict.fromkeys(columns))
        if not names or levels < 1 or max_step_reward <= 0 or (lengths <= FUTURE).any():
            raise ValueError("Expected generated terrain, positive reward ceiling and motions longer than 11 frames")
        self.rows = len(names) * levels
        self.column_offsets = torch.tensor([names.index(name) * levels for name in columns], device=device)

        # Restart the bin grid at each file boundary. Keep short final bins.
        valid = lengths - FUTURE
        sizes = (valid + bin_frames - 1) // bin_frames
        assert len(lengths) > 40
        self.cut = int(sizes[:40].sum())
        self.draws = torch.zeros(2, device=device, dtype=torch.long)
        self.width = int(sizes.sum())
        self.bin_motion = torch.arange(len(lengths), device=device).repeat_interleave(sizes)
        self.first_bin = sizes.cumsum(0) - sizes
        self.bin_start = (torch.arange(self.width, device=device) - self.first_bin[self.bin_motion]) * bin_frames
        self.bin_size = (valid[self.bin_motion] - self.bin_start).clamp_max(bin_frames)
        self.last_start = valid - 1
        # Encode (row, source frame) as one index for the upstream return estimator.
        # The unused tail lets the bootstrap look one frame ahead without changing files.
        self.frames_per_row = int(lengths.sum())
        self.file_start = lengths.cumsum(0) - lengths
        motion = torch.arange(len(lengths), device=device).repeat_interleave(lengths)
        local = torch.arange(self.frames_per_row, device=device) - self.file_start[motion]
        self.frame_bin = self.first_bin[motion] + torch.minimum(local, self.last_start[motion]) // bin_frames
        super().__init__(
            cfg,
            self.rows * self.width,
            self.rows * self.frames_per_row,
            num_envs,
            max_step_reward,
            device,
        )
        self.row_ids = torch.arange(self.rows, device=device, dtype=torch.float64)[:, None]
        self._build_cdf()

    def encode(self, columns, levels, motion, frame):
        row = self.column_offsets[columns] + levels
        return row * self.frames_per_row + self.file_start[motion] + torch.minimum(frame, self.last_start[motion])

    def _bins(self, frames):
        return (frames // self.frames_per_row) * self.width + self.frame_bin[frames % self.frames_per_row]

    def _clip_end_value(self):
        values = self.value.view(self.rows,self.width)
        means = torch.stack([values[:,:self.cut].mean(1),values[:,self.cut:].mean(1)])
        group = (self._bins(self._frames) % self.width >= self.cut).long()
        return means[group,self._frames // self.frames_per_row]

    def _distribution(self):
        return self._build_cdf(update=True)

    def _merge_samples(self, new, total):
        if dist.is_initialized():
            dist.all_reduce(new)
            dist.all_reduce(total)
        super()._merge_samples(new, total)

    def _build_cdf(self, update=False):
        cfg = self.cfg
        values = self.value.view(self.rows, self.width)
        counts = self.count.view_as(values)
        effort = self.effort.view_as(values)
        tables = []
        for col in (slice(None,self.cut), slice(self.cut,None)):
            visited = counts[:,col].amax(1) > 0
            focus = torch.softmax(-cfg.steepness * values[:,col] / self.v_max, dim=1).double()
            memory = effort[:,col]
            if update:
                memory.add_(focus.square() * visited[:,None])
            keep = memory / memory.sum(1,keepdim=True).clamp_min(1e-30)
            weights = (1 - cfg.explore - cfg.keep) * focus + cfg.keep * keep
            cdf = weights.cumsum(1)
            tables.append((self.row_ids + cdf / cdf[:, -1:]).flatten())
        self.ready = torch.stack([counts[:,:self.cut].amax(1)>0,counts[:,self.cut:].amax(1)>0])
        self.cdf = tables
        return tables

    def sample(self, columns, levels):
        row = self.column_offsets[columns] + levels
        device = row.device
        seed = torch.rand(row.shape,device=device) < .5
        self.draws.add_(torch.stack([(~seed).sum(),seed.sum()]))
        explore = (torch.rand(row.shape, device=device) < self.cfg.explore) | ~self.ready[seed.long(),row]
        query = row.double() + torch.rand(row.shape, device=device)
        options = []
        for table,offset,width in ((self.cdf[0],0,self.cut),(self.cdf[1],self.cut,self.width-self.cut)):
            target = torch.searchsorted(table, query, right=True) - row * width
            uniform = torch.randint(width,row.shape,device=device)
            options.append(offset + torch.where(explore,uniform,target.clamp(0,width-1)))
        bins = torch.where(seed,options[1],options[0])
        frame = self.bin_start[bins] + (torch.rand(row.shape, device=device) * self.bin_size[bins]).long()
        # Shift only focused/retained targets. Exploration still reaches the end of every clip.
        # Short prefixes use the available range instead of piling up starts at frame zero.
        span = (frame - self.lead_min + 1).clamp(1, self.lead_max - self.lead_min + 1)
        lead = self.lead_min + (torch.rand(row.shape, device=device) * span).long()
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
