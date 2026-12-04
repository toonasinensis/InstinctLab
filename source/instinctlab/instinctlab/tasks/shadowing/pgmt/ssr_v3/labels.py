"""Relabel pre-reset real transitions without crossing resets or collection ends."""

import torch


@torch.no_grad()
def first_contact_labels(position, rotation_xy, foot1, contact0, contact1, done, max_steps):
    """All inputs have [time, env, ...]; labels use the CURRENT base-heading frame.

    contact1 and foot1 must be captured before the simulator auto-reset. Failed
    and timed-out transitions are excluded, even if they also report contact.
    Only frames starting with a swinging foot supervise that foot's prediction.
    """
    steps, envs = done.shape
    target = position.new_zeros(steps, envs, 2, 2)
    valid = torch.zeros(steps, envs, 2, dtype=torch.bool, device=position.device)
    next_point = position.new_zeros(envs, 2, 3)
    next_time = torch.full((envs, 2), steps + max_steps + 1, device=position.device, dtype=torch.long)
    for t in reversed(range(steps)):
        next_time[done[t]] = steps + max_steps + 1
        hit = contact1[t].bool() & ~done[t, :, None]
        next_point = torch.where(hit[..., None], foot1[t], next_point)
        next_time = torch.where(hit, t, next_time)
        offset = next_point[..., :2] - position[t, :, None, :2]
        target[t] = torch.einsum("nji,nfj->nfi", rotation_xy[t], offset)
        valid[t] = ~contact0[t].bool() & ~done[t, :, None] & (next_time - t < max_steps)
    return target, valid
