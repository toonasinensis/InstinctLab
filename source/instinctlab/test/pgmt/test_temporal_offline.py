"""Regression tests for temporal padding, action split, gradients and camera projection."""

import torch

from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal import LAGS, TemporalModel, visibility
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_data import donor_indices, split
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_metrics import full


def test_temporal():
    torch.manual_seed(42)
    raw = torch.randint(200, 2000, (3, 28, 32, 48), dtype=torch.int16)
    prop = torch.randn(3, 28, 5, 93)
    for mode in LAGS:
        m = TemporalModel(mode)
        n = m.encoder.prefix
        mask = torch.ones((3, n + 8), dtype=torch.bool)
        mask[0, :n] = False
        z = m.encoder(raw[:, : n + 8], prop[:, : n + 8], mask)
        assert z.shape == (3, 8, 64)
        m.decoder(z).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        with torch.no_grad():
            reference, swap, _ = full(m.encoder, raw[:, : n + 8], prop[:, : n + 8], mask, raw[:, : n + 8])
            torch.testing.assert_close(reference[:, n:], z)
            torch.testing.assert_close(swap[:, n:], z)
            empty = full(m.encoder, raw[:1, n : n + 8], prop[:1, n : n + 8], mask[:1, n:])[0]
            torch.testing.assert_close(z[:1], empty, atol=1e-5, rtol=1e-4)
            changed = raw[:, : n + 8].clone()
            changed[:, -1] = 0
            altered = m.encoder(changed, prop[:, : n + 8], mask)
            torch.testing.assert_close(altered[:, :-1], z[:, :-1])


def test_visibility():
    xyz = torch.tensor([0.0, 0.0, -1.0]).expand(1, 23, 1, 3)
    cam = torch.zeros(1, 23, 7)
    cam[..., 6] = 1
    depth = torch.zeros(1, 23, 32, 48, dtype=torch.int16)
    depth[:, 0] = 1000
    depth[:, 1:] = 500
    robot = torch.zeros_like(depth, dtype=torch.bool)
    v, h, u = visibility(xyz, cam, depth, robot, (32.0, 32.0))
    assert v.sum() == 1 and h.sum() == 20 and u.sum() == 2
    robot[:, 0] = True
    assert visibility(xyz, cam, depth, robot, (32.0, 32.0))[2].all()


def test_split():
    rows = [
        dict(clip=c, frame=7, category="Run", terrain=t, level=l)
        for c in ("a", "b", "c")
        for t, l in (("flat", 0), ("stairs", 8))
    ]
    groups, held = split(rows)
    assert all(rows[i]["clip"] not in held and rows[i]["level"] != 8 for i in groups["train"])
    for i, j in enumerate(donor_indices(rows)):
        assert rows[i]["clip"] == rows[j]["clip"] and rows[i]["terrain"] != rows[j]["terrain"]
