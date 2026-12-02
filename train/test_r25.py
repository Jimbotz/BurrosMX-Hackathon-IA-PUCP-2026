import unittest

import torch

from modelo_r25 import WeatherContext


class TestWeatherContext(unittest.TestCase):
    def test_distant_signal_reaches_global_attentive_cell_only(self):
        torch.manual_seed(5)
        local_model = WeatherContext(8, False).eval()
        global_model = WeatherContext(8, True).eval()
        global_model.load_state_dict(local_model.state_dict())
        sample = torch.randn(1, 8, 17, 13)
        changed = sample.clone()
        changed[0, :, 16, 12] += torch.arange(8)
        for model in (local_model, global_model):
            difference = (model(sample) - model(changed))[0, :, 0, 0]
            if model is local_model:
                torch.testing.assert_close(difference, torch.zeros_like(difference))
            else:
                self.assertGreater(difference.abs().max().item(), 1e-5)
        global_model(sample).square().mean().backward()
        self.assertGreater(global_model.attention.in_proj_weight.grad.abs().sum().item(), 0)
