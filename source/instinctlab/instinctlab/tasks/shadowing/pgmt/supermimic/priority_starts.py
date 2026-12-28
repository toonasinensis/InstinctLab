"""Han Yu et al., prioritized imagination starts adapted to the PGMT R6c learner."""

import torch
import torch.distributed as dist

EMA_RATE = 0.05


def update_bins(ema, index, values, valid):
    counts = torch.zeros_like(ema).scatter_add_(0, index, valid.float())
    sums = torch.zeros_like(ema).scatter_add_(0, index, torch.where(valid, values, 0.0).float())
    if dist.is_initialized():
        moments = torch.stack((counts, sums))
        dist.all_reduce(moments)
        counts, sums = moments.unbind()
    mean = sums / counts.clamp_min(1)
    ema.copy_(torch.where(counts > 0, torch.where(ema > 0, ema.lerp(mean, EMA_RATE), mean), ema))


def relative(ema):
    # Preserve torch.median's lower middle and empty-bin semantics without
    # waiting on the host for the shape of a boolean-indexed CUDA tensor.
    positive = ema > 0
    middle = (positive.long().sum().clamp_min(1) - 1) // 2
    ordered = ema.masked_fill(~positive, float("inf")).sort().values
    median = ordered.gather(0, middle.view(1)).clamp_min(1e-10)
    return torch.where(ema > 0, ema / median, 1.0)


def prioritize(values, ema, batch, generator):
    rank = values.argsort(stable=True).argsort()
    bins = rank * len(ema) // len(values)
    low = 1.5 - torch.arange(len(ema), device=values.device) / (len(ema) - 1)
    score = low * relative(ema).clamp(1 / 6, 6)
    q = (0.75 * score / score.mean() + 0.25).clamp(1 / 6, 6)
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
    compact = wm.execution.compact_references
    context = mdp.context(wm.start(data), features_only=True) if compact else mdp.context(wm.start(data))
    features = wm.features_forward if compact else wm.features
    x, _, _ = features(data["state"][:, 0], data["history"][:, 0], data["support"][:, 0], context, ids, noise)
    values = runner.value(x)
    indices, group, weights = prioritize(values, runner.start_ema, wm.num_envs, generator)
    metrics = {
        "Sampling/candidate_value": values.mean(),
        "Sampling/selected_value": values[indices].mean(),
        "Sampling/low_quartile_fraction": (group < len(runner.start_ema) // 4).float().mean(),
        "Sampling/importance_std": weights.std(),
    }
    return {k: v[indices] for k, v in data.items()}, group, weights, metrics
