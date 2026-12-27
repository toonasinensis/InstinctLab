"""Full episode reconstruction, history intervention and state drift diagnostics."""

import torch
from torch.nn import functional as F


def full(encoder, raw, prop, valid, donor=None):
    x = encoder.features(raw, prop)
    alternate = None
    if donor is not None:
        alternate = encoder.features(donor, prop)
    if encoder.gru is None:
        return encoder.stack(x, valid), encoder.stack(x, valid, donor=alternate), None
    states = encoder.recurrent(x, valid)
    z = F.layer_norm(states.float(), (64,))
    if alternate is None:
        return z, z, states
    # At each query use only the donor's past images. Recompute current h with the true frame.
    prior = encoder.recurrent(alternate, valid)
    initial = torch.cat((torch.zeros_like(prior[:, :1]), prior[:, :-1]), 1)
    changed = encoder.gru(x.flatten(0, 1), initial.flatten(0, 1)).view_as(states)
    return z, F.layer_norm(changed.float(), (64,)), states


@torch.no_grad()
def probe(encoder, data, ids, previous=None):
    raw, prop, ok = data.raw[ids, :32], data.prop[ids, :32], data.ok[ids, :32]
    z, _, h = full(encoder, raw, prop, ok)
    result = {}
    if previous is not None:
        result["z_rms"] = float((z - previous[0]).square().mean().sqrt())
        if h is not None:
            result["h_rms"] = float((h - previous[1]).square().mean().sqrt())
    if h is not None:
        for warm in (0, 4, 8, 16):
            x = encoder.features(raw[:, 31 - warm :], prop[:, 31 - warm :])
            state = encoder.recurrent(x, ok[:, 31 - warm :])[:, -1]
            result[f"burn_{warm}_z_rms"] = float((F.layer_norm(state.float(), (64,)) - z[:, -1]).square().mean().sqrt())
    return result, (z, h)


def components(residual):
    """Orthogonal least squares on the 17x11, 10 cm grid. RMS values in metres."""
    grid = residual.unflatten(-1, (17, 11))
    x = torch.arange(-8, 9, device=grid.device, dtype=grid.dtype).view(17, 1)
    y = torch.arange(-5, 6, device=grid.device, dtype=grid.dtype).view(1, 11)
    mean = grid.mean((-1, -2), keepdim=True)
    plane = sum(v * (grid * v).mean((-1, -2), keepdim=True) / v.square().mean() for v in (x, y))
    return dict(
        offset=mean.flatten(-2),
        tilt=plane.flatten(-2),
        shape=(grid - mean - plane).flatten(-2),
        centered=(grid - mean).flatten(-2),
        adjacent=torch.cat((grid.diff(dim=-1).flatten(-2), grid.diff(dim=-2).flatten(-2)), -1),
    )


@torch.no_grad()
def evaluate(model, target, data, output, target_decoder=None):
    report = {}
    for group in ("motion", "terrain", "both"):
        totals = {}
        for ids in torch.tensor(data.groups[group], device=data.device).split(32):
            masks = data.masks(ids)
            donors = data.donor[ids]
            times = torch.arange(100, device=data.device)[None, :, None]
            # Restrict both sides of the replacement test to matched and unbroken histories.
            paired = (data.ok[donors] & data.ok[ids]).long().cumprod(1).bool()[:, :, None] & (times > 0)
            y = data.height[ids].float()
            for label, enc in (("online", model.encoder), ("ema", target)):
                z, swap, _ = full(enc, data.raw[ids], data.prop[ids], data.ok[ids], data.raw[donors])
                decoder = target_decoder if label == "ema" and target_decoder is not None else model.decoder
                pred = decoder(z)
                changed = decoder(swap)
                live = data.ok[ids, :, None]
                for name, residual in components(pred - y).items():
                    record(totals, label + "/" + name, residual.square(), live.expand_as(residual))
                    if name == "shape":
                        record(totals, label + "/history_shape", residual.square(), masks["history"])
                        record(totals, label + "/feet_shape", residual.square(), masks["feet"])
                if target_decoder is not None:
                    other = model.decoder if label == "ema" else target_decoder
                    record(totals, label + "/cross_decoder", (other(z) - y).square(), masks["all"])
                if label == "online":
                    original = z
                else:
                    delta = (original - z).square().mean(-1, keepdim=True)
                    record(totals, "ema_lag", delta, data.ok[ids, :, None])
                error = (pred - y).square()
                for name, mask in masks.items():
                    record(totals, label + "/" + name, error, mask)
                for name in ("history", "feet", "foot_history"):
                    mask = masks[name] & paired
                    record(totals, label + "/paired_" + name, error, mask)
                    record(totals, label + "/swap_" + name, (changed - y).square(), mask)
                if group == "motion" and label == "ema" and not (output / "example.pt").exists():
                    best = (masks["history"] & paired).sum(-1).flatten().argmax().item()
                    i, t = divmod(best, 100)
                    torch.save(
                        dict(
                            row=data.rows[int(ids[i])],
                            time=t,
                            raw=data.raw[ids[i], : t + 1].cpu(),
                            target=y[i, t].cpu(),
                            prediction=pred[i, t].cpu(),
                            swap=changed[i, t].cpu(),
                            visible=masks["now"][i, t].cpu(),
                            history=masks["history"][i, t].cpu(),
                        ),
                        output / "example.pt",
                    )
        report[group] = {}
        for name, values in totals.items():
            squared, count = values.tolist()
            if not count:
                raise ValueError(f"No data for {group}/{name}")
            report[group][name] = dict(rms=(squared / count) ** 0.5, points=int(count))
    return report


def record(totals, name, error, mask):
    result = torch.stack((torch.where(mask, error, 0).sum(dtype=torch.float64), mask.sum()))
    if name not in totals:
        totals[name] = result
    else:
        totals[name] += result
