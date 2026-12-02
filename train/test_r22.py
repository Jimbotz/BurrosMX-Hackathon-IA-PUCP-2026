import unittest

import torch

from modelo_r22 import ScaleHeads


class TestScaleHeads(unittest.TestCase):
    def test_split_removes_constant_fine_grid_bias(self):
        fixed = ScaleHeads(8, False)
        split = ScaleHeads(8, True)
        with torch.no_grad():
            fixed.detail.weight.zero_()
            fixed.detail.bias.fill_(2)
        split.load_state_dict(fixed.state_dict())
        x = torch.randn(2, 8, 70, 35)
        self.assertEqual(split(x).shape, (2, 4, 70, 35))
        torch.testing.assert_close(fixed(x) - split(x), torch.full((2, 4, 70, 35), 2.0))

    def test_split_trains_both_heads(self):
        model = ScaleHeads(8, True)
        x = torch.randn(2, 8, 70, 35)
        model(x).square().mean().backward()
        self.assertGreater(model.regional[1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.detail.weight.grad.abs().sum().item(), 0)
