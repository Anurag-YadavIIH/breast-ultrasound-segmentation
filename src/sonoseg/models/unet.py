"""The study's U-Net, built from the settings in configs/study.yaml (PREREGISTRATION section 6).

MONAI's UNet: an encoder that halves the resolution 4 times (strides 2, 2, 2, 2) while widening
from 16 to 256 channels, a decoder that mirrors it, and skip connections that pass encoder
features straight to the decoder so fine detail (the lesion border) is not lost in the
bottleneck. Two residual units per level make each block learn a correction on top of its
input, which trains more stably than plain stacked convolutions.
Output: one channel of logits; sigmoid turns it into lesion probability per pixel.
"""

from __future__ import annotations

from typing import Any

from monai.networks.nets.unet import UNet
from torch import nn


def build_unet(model_cfg: dict[str, Any]) -> nn.Module:
    return UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=tuple(model_cfg["channels"]),
        strides=tuple(model_cfg["strides"]),
        num_res_units=model_cfg["num_res_units"],
    )
