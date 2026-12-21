"""Han Yu et al., eqs. 10 and 11 adapted to Jin's reset and R6c learner."""
import torch

EMA_RATE = 0.05


def update_bins(ema, index, values, valid):
    counts = torch.zeros_like(ema).scatter_add_(0, index, valid.float())
    sums = torch.zeros_like(ema).scatter_add_(0, index, torch.where(valid, values, 0.).float())
    mean = sums / counts.clamp_min(1)
    ema.copy_(torch.where(counts > 0, torch.where(ema > 0, ema.lerp(mean, EMA_RATE), mean), ema))


def relative(ema):
    median = ema[ema > 0].median().nan_to_num(nan=1.).clamp_min(1e-10)
    return torch.where(ema > 0, ema / median, 1.)


class ErrorReset:
    def __init__(self, lengths):
        valid = lengths.long() - 11
        sizes = (valid + 49) // 50
        self.first = sizes.cumsum(0) - sizes
        self.motion = torch.arange(len(valid), device=valid.device).repeat_interleave(sizes)
        self.start = (torch.arange(len(self.motion), device=valid.device) - self.first[self.motion]) * 50
        self.span = (valid[self.motion] - self.start).clamp_max(50)
        self.ema = torch.zeros_like(self.motion, dtype=torch.float)
        self.counts = torch.zeros(2, device=valid.device, dtype=torch.long)
        self.refresh()

    def refresh(self):
        self.cdf = relative(self.ema).clamp(0.2, 5.).double().cumsum(0)
        self.cdf = self.cdf / self.cdf[-1]

    def update(self, motion, frame, errors):
        index = self.first[motion] + frame.clamp_min(0).long() // 50
        # Near clip end the last 11 frames are not legal reset starts.
        index = torch.minimum(index, torch.cat((self.first[1:], self.first.new_tensor([len(self.ema)])))[motion]-1)
        update_bins(self.ema, index.flatten(), errors.flatten(), (errors >= 0).flatten())
        self.refresh()

    def mix(self, motion, frame):
        coin, draw, within = torch.rand(3, len(frame), device=frame.device)
        use = coin < .2
        bins = torch.searchsorted(self.cdf, draw.double(), right=True)
        self.counts[0] += len(frame)
        self.counts[1] += use.sum()
        chosen = self.start[bins] + (within * self.span[bins]).long()
        return torch.where(use, self.motion[bins], motion), torch.where(use, chosen, frame)


def prioritize(values, ema, batch, generator):
    rank = values.argsort(stable=True).argsort()
    bins = rank * 32 // len(values)
    low = 1.5 - torch.arange(32, device=values.device) / 31
    score = low * relative(ema).clamp(1/6, 6)
    q = (.75 * score / score.mean() + .25).clamp(1/6, 6)
    selected = torch.multinomial(q[bins], batch, replacement=False, generator=generator)
    group = bins[selected]
    weight = q[group].rsqrt()
    return selected, group, weight / weight.mean()


@torch.no_grad()
def choose_starts(runner, data):
    wm, mdp = runner.wm_env, runner.mdp
    ids = data["env_id"]
    generator = runner.generators["actor"]
    noise = {k: v[0] for k, v in mdp.draw_rollout_noise(len(ids), 0, generator)[1].items()}
    x, _, _ = wm.features(data["state"][:, 0], data["history"][:, 0], data["support"][:, 0],
                          mdp.context(wm.start(data)), ids, noise)
    values = runner.value(x)
    indices, group, weights = prioritize(values, runner.start_ema, wm.num_envs, generator)
    runner.sampling_metrics = {
        "Sampling/candidate_value": values.mean(),
        "Sampling/selected_value": values[indices].mean(),
        "Sampling/low_quartile_fraction": (group < 8).float().mean(),
        "Sampling/importance_std": weights.std(),
    }
    return {k: v[indices] for k, v in data.items()}, group, weights
