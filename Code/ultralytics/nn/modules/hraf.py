# Ultralytics AGPL-3.0 License
"""Content-dependent P3-to-P2 upsampling and semantic-detail fusion.

The existing context-refined P3 branch is read without modification. The P2
path uses feature-aggregated upsampling, semantic filtering and adaptive fusion.
Implementation provenance and historical experiments are documented in
Code/README_HRAF.md.
"""

import torch
from torch import nn
import torch.nn.functional as F

from .conv import Conv


class FeatureAggregatedUpsample(nn.Module):
    """Predict a normalized local kernel independently for each output subpixel."""

    def __init__(self, channels, kernel=3, scale=2):
        super().__init__()
        if kernel < 1 or kernel % 2 != 1 or scale < 1:
            raise ValueError("HRAF requires an odd positive kernel and a positive scale")
        self.kernel, self.scale = kernel, scale
        self.compress = Conv(channels, max(8, channels // 4), 1)
        self.kernel_encoder = nn.Conv2d(max(8, channels // 4), kernel * kernel * scale * scale, 3, padding=1)

    def forward(self, feature):
        b, c, h, w = feature.shape
        logits = self.kernel_encoder(self.compress(feature))
        kernels = logits.reshape(b, self.kernel ** 2, self.scale ** 2, h, w)
        kernels = kernels.float().softmax(dim=1).to(feature.dtype)
        # Keep the neighborhood at the coarse resolution: avoid constructing
        # a [B,C,K*K,2H,2W] tensor on the high-resolution P2 grid.
        neighbors = F.unfold(feature, self.kernel, padding=self.kernel // 2)
        neighbors = neighbors.reshape(b, c, self.kernel ** 2, h, w)
        aggregate = torch.einsum("bckhw,bkshw->bcshw", neighbors, kernels)
        return F.pixel_shuffle(aggregate.reshape(b, c * self.scale ** 2, h, w), self.scale)


class HRAF(nn.Module):
    """[coarse P3, detail P2] -> refined, adaptively fused high-resolution feature."""

    def __init__(self, coarse_channels, detail_channels, channels, kernel=3, scale=2):
        super().__init__()
        self.channels, self.scale = channels, scale
        self.coarse = Conv(coarse_channels, channels, 1)
        self.detail = Conv(detail_channels, channels, 1)
        self.faus = FeatureAggregatedUpsample(channels, kernel, scale)
        self.global_gate = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                         nn.Conv2d(2 * channels, max(8, channels // 4), 1),
                                         nn.SiLU(), nn.Conv2d(max(8, channels // 4), channels, 1))
        self.local_gate = nn.Sequential(Conv(2 * channels, channels, 1),
                                        nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, features):
        coarse, detail = features
        lifted = self.faus(self.coarse(coarse))
        detail = self.detail(detail)
        if lifted.shape != detail.shape:
            raise ValueError(f"HRAF adjacent scales must align: {lifted.shape} versus {detail.shape}")
        refined = detail * lifted.sigmoid()
        descriptor = torch.cat((refined, lifted), dim=1)
        weight = (self.global_gate(descriptor) + self.local_gate(descriptor)).sigmoid()
        return weight * refined + (1 - weight) * lifted
