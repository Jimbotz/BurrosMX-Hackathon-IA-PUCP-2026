import unittest

import numpy as np
import torch

from modelo_r33 import Compact33


class TestCompact33(unittest.TestCase):
    def test_scored_horizon_uses_latest_gfs_in_both_terrain_variants(self):
        static = {
            "gfs_lats": np.linspace(-8, -12, 17),
            "gfs_lons": np.linspace(-79, -76, 13),
            "wrf_lats": np.linspace(-10.8, -9, 70),
            "wrf_lons": np.linspace(-78, -77.1, 35),
            "dem": np.tile(np.linspace(0, 3500, 70)[:, None], (1, 35)),
        }
        torch.manual_seed(0)
        torch.set_num_threads(2)
        for learned in (True, False):
            with self.subTest(learned=learned):
                model = Compact33(static, learned)
                coarse = torch.randn(2, 3, 17, 13, 4, requires_grad=True)
                prediction = model(coarse)
                self.assertEqual(prediction.shape, (2, 3, 70, 35, 4))
                prediction[:, 0].square().mean().backward()
                self.assertTrue(torch.isfinite(coarse.grad).all())
                self.assertGreater(coarse.grad[:, 2].abs().sum().item(), 0)
