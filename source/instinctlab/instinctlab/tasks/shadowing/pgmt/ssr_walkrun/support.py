"""Continuous sole support on the existing fixed bilinear terrain raster."""

import torch


def soft_stance_deficiency(points, heightfield, height_scale, boundary_scale):
    """Return [batch, feet] deficiency; gradients include sole position/rotation.

    Height agreement is Gaussian, rather than a hard distance comparison. Soft
    raster coverage suppresses zero-padding outside the map without a boolean
    validity gate. The fixed raster itself is not optimized. Bilinear sampling
    is differentiable almost everywhere, with slope changes at cell boundaries.
    """
    height, _ = heightfield.query(points[..., :2])
    gap = points[..., 2] - height
    agreement = torch.exp(-0.5 * (gap / height_scale).square())
    lower = points[..., :2] - heightfield.origin
    upper = heightfield.origin + heightfield.extent - points[..., :2]
    coverage = (torch.sigmoid(lower / boundary_scale) * torch.sigmoid(upper / boundary_scale)).prod(-1)
    return 1 - (agreement * coverage).mean(-1)
