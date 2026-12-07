"""CPU tensor contracts for HeightField scan/gradient modes. Run: python -m instinctlab.tasks.shadowing.pgmt.test_heightfield_modes"""

import torch
from torch.nn import functional as F

from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField


def step_raster():
    # 5 cm raster, 0.2 m step whose riser is on node x=1.0 m (column 20), like the training stairs.
    heights = torch.zeros(41, 61, dtype=torch.float64)
    heights[:, 20:] = 0.2
    return heights, (0.0, 0.0), 0.05


def reference(heights, origin, resolution, xy):
    extent = torch.tensor([heights.shape[1] - 1, heights.shape[0] - 1], dtype=xy.dtype) * resolution
    coordinates = 2 * (xy - torch.tensor(origin, dtype=xy.dtype)) / extent - 1
    return F.grid_sample(heights[None, None], coordinates.reshape(1, 1, -1, 2), align_corners=True).reshape(xy.shape[:-1])


def test_default_is_unchanged():
    heights, origin, res = step_raster()
    field = HeightField(heights, origin, res)
    xy = torch.tensor([[0.97, 1.0], [1.01, 0.5], [0.4, 0.3]], dtype=torch.float64, requires_grad=True)
    value, valid = field.query(xy)
    expected = reference(heights, origin, res, xy)
    assert valid.all() and torch.equal(value, expected)
    assert torch.equal(torch.autograd.grad(value.sum(), xy)[0], torch.autograd.grad(expected.sum(), xy)[0])
    position = torch.tensor([[0.6, 1.0, 0.8]], dtype=torch.float64)
    local, _ = field.local(position, torch.zeros(1, dtype=torch.float64))
    xy_local = field.local_xy + position[:, None, :2]
    assert torch.allclose(local, (reference(heights, origin, res, xy_local) - 0.8).clamp(-5, 5))


def test_nearest_scan():
    heights, origin, res = step_raster()
    field = HeightField(heights, origin, res, scan_mode="nearest")
    position = torch.tensor([[1.52, 1.0, 0.8]], dtype=torch.float64, requires_grad=True)
    local, valid = field.local(position, torch.zeros(1, dtype=torch.float64))
    assert valid.all()
    # Every scan value is a raster node value: 0 or 0.2 minus pelvis height, never an intermediate ramp value.
    assert torch.isclose(local + 0.8, torch.tensor(0.0, dtype=torch.float64)).logical_or(
        torch.isclose(local + 0.8, torch.tensor(0.2, dtype=torch.float64))
    ).all()
    gradient = torch.autograd.grad(local.sum(), position)[0]
    assert torch.equal(gradient[0, :2], torch.zeros(2, dtype=torch.float64))  # no xy gradient through the scan
    assert gradient[0, 2] == -local.numel()  # pelvis-height gradient retained
    # Point queries stay bilinear in nearest-scan mode.
    xy = torch.tensor([[0.975, 1.0]], dtype=torch.float64)
    assert torch.isclose(field.query(xy)[0], torch.tensor([0.1], dtype=torch.float64)).all()


def test_blurred_gradient_keeps_values():
    heights, origin, res = step_raster()
    sharp = HeightField(heights, origin, res)
    smooth = HeightField(heights, origin, res, grad_sigma=0.05)
    xs = torch.linspace(0.70, 1.30, 61, dtype=torch.float64)
    xy = torch.stack((xs, torch.full_like(xs, 1.0)), -1).requires_grad_()
    v_sharp = sharp.query(xy)[0]
    v_smooth = smooth.query(xy)[0]
    assert torch.allclose(v_sharp, v_smooth, rtol=0, atol=1e-12)  # forward values identical (up to a+b-b rounding)
    g_sharp = torch.autograd.grad(v_sharp.sum(), xy)[0][:, 0]
    g_smooth = torch.autograd.grad(v_smooth.sum(), xy)[0][:, 0]
    # Sharp slope is nonzero only inside the riser cell; the blurred one spreads over ~+-15 cm with a lower peak.
    assert (g_sharp != 0).sum() <= 6 and (g_smooth > 1e-3).sum() > 20
    assert g_smooth.max() < 0.5 * g_sharp.max()
    # Integral of the slope (total rise) is preserved up to sampling error.
    assert abs(float(g_smooth.sum() * 0.01) - 0.2) < 0.02
    with torch.no_grad():
        assert torch.equal(smooth.query(xy)[0], v_sharp)


if __name__ == "__main__":
    for test in (test_default_is_unchanged, test_nearest_scan, test_blurred_gradient_keeps_values):
        test()
        print("PASS", test.__name__)
