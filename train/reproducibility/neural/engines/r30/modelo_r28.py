"""Independent spatial warps for groups of coarse-grid features."""
import torch
from torch.nn import functional as F


def grouped_warp(coarse, coordinates, offsets):
    batch, channels = coarse.shape[:2]
    height, width = coordinates.shape[1:3]
    groups = offsets.shape[1] // 2
    fields = coarse.reshape(batch * groups, channels // groups, *coarse.shape[-2:])
    shift = torch.tanh(offsets).reshape(batch, groups, 2, height, width).permute(0, 1, 3, 4, 2) * .20
    grid = (coordinates[:, None] + shift).reshape(batch * groups, height, width, 2)
    warped = F.grid_sample(fields, grid.to(coarse.dtype), align_corners=True, padding_mode='border')
    return warped.reshape(batch, channels, height, width)
