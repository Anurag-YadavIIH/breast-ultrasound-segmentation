"""Batch augmentation on the training device: random horizontal flip and random affine.

PREREGISTRATION section 6: flip with p = 0.5, rotation within +/- 10 degrees, scale 0.9 to 1.1,
no intensity augmentation (it could interact with the filters being compared).

Why written in plain PyTorch instead of MONAI transforms: it runs on the GPU for a whole batch
at once (no CPU data-loader bottleneck on Kaggle), it uses one seeded generator so a run is
repeatable, and it is short enough to explain line by line.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def augment(
    images: torch.Tensor,
    masks: torch.Tensor,
    gen: torch.Generator,
    flip_p: float = 0.5,
    rotate_deg: float = 10.0,
    scale: tuple[float, float] = (0.9, 1.1),
) -> tuple[torch.Tensor, torch.Tensor]:
    """images and masks: (N, 1, H, W) float. Returns augmented copies of both.

    Each sample gets its own flip, angle and scale. One 2x3 affine matrix per sample describes
    all three; affine_grid turns it into sampling coordinates and grid_sample reads the input
    there. The image is sampled bilinearly, the mask by nearest neighbour so it stays 0/1.
    Pixels that come from outside the image are 0 (black), like BUSI's own borders.
    """
    n = images.shape[0]
    dev = images.device
    # Draw all random numbers on the CPU generator, then move: a CPU generator gives the same
    # numbers on any machine, so augmentation is identical on CPU and GPU runs.
    u = torch.rand(n, 3, generator=gen)
    flip = torch.where(u[:, 0] < flip_p, -1.0, 1.0)
    angle = (u[:, 1] * 2 - 1) * math.radians(rotate_deg)
    s = scale[0] + u[:, 2] * (scale[1] - scale[0])
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(n, 2, 3)
    # affine_grid maps output coordinates to input coordinates, so dividing by s zooms in when
    # s > 1. The flip multiplies the x column by -1.
    theta[:, 0, 0] = cos / s * flip
    theta[:, 0, 1] = -sin / s
    theta[:, 1, 0] = sin / s * flip
    theta[:, 1, 1] = cos / s
    theta = theta.to(dev)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    img = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    msk = F.grid_sample(masks, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return img, msk
