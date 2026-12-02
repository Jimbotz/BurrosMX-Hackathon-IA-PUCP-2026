import unittest

import numpy as np

from r15_objectives import recent_weather_weights


class TestRecentWeatherWeights(unittest.TestCase):
    def test_weather_similar_to_recent_days_gets_more_weight_without_heldout_inputs(self):
        times = [f"202405{i:02d}{h:02d}" for i in range(1, 13) for h in (0, 3)]
        fit = np.arange(len(times)) < 20
        recent = fit & (np.arange(len(times)) >= 12)
        gfs = np.zeros((len(times), 17, 13, 4), dtype=np.float32)
        gfs[12:, ..., 2] = -8.
        weights = recent_weather_weights(gfs, times, fit, recent)
        self.assertGreater(weights[recent].mean(), weights[fit & ~recent].mean())
        self.assertAlmostEqual(float(weights[fit].mean()), 1.0, places=6)
        np.testing.assert_array_equal(weights[::2], weights[1::2])
        gfs[~fit] = -999.
        np.testing.assert_array_equal(weights, recent_weather_weights(gfs, times, fit, recent))
