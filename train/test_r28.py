import unittest

import torch
from torch.nn import functional as F

from modelo_r28 import grouped_warp


class TestGroupedWarp(unittest.TestCase):
    def test_matches_shared_sample_at_zero_and_moves_groups_independently(self):
        source = torch.arange(120, dtype=torch.float32).reshape(1, 4, 5, 6)
        axes = torch.linspace(-.8, .8, 5)
        north, east = torch.meshgrid(axes, axes, indexing="ij")
        coordinates = torch.stack((east, north), dim=-1)[None]
        offsets = torch.zeros(1, 4, 5, 5)
        expected = F.grid_sample(source, coordinates, align_corners=True, padding_mode="border")
        torch.testing.assert_close(grouped_warp(source, coordinates, offsets), expected)
        offsets[:, 2] = 2
        offsets.requires_grad_()
        modified = grouped_warp(source, coordinates, offsets)
        torch.testing.assert_close(modified[:, :2], expected[:, :2])
        self.assertGreater((modified[:, 2:] - expected[:, 2:]).abs().max().item(), .1)
        modified.mean().backward()
        self.assertTrue(torch.isfinite(offsets.grad).all())
