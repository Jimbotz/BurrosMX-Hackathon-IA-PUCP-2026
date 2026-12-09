"""Residual decoder with separate regional and fine-grid heads."""
from torch import nn
from torch.nn import functional as F


class ScaleHeads(nn.Module):
    def __init__(self, channels, split):
        super().__init__()
        self.split = split
        self.regional = nn.Sequential(
            nn.AvgPool2d(4, ceil_mode=True, count_include_pad=False),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, 4, 1),
        )
        self.detail = nn.Conv2d(channels, 4, 1)

    def forward(self, features):
        regional = F.interpolate(
            self.regional(features), size=features.shape[-2:], mode="bilinear", align_corners=False
        )
        detail = self.detail(features)
        if self.split:
            detail = detail - F.avg_pool2d(detail, 9, stride=1, padding=4, count_include_pad=False)
        return regional + detail
