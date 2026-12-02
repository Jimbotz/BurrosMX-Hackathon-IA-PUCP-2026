import unittest

import numpy as np

from modelo_r31 import solar_exposure


class TestSolarExposure(unittest.TestCase):
    def test_flat_terrain_matches_horizontal_and_morning_favors_east(self):
        static = {"wrf_lats": np.linspace(-10, -9.9, 5), "wrf_lons": np.linspace(-77, -76.9, 4),
                  "dem": np.zeros((5, 4))}
        dates = ["2024060105", "2024060113", "2024060121"]
        horizontal = solar_exposure(dates, static, False)
        np.testing.assert_allclose(solar_exposure(dates, static, True), horizontal)
        static["dem"] = np.tile(np.arange(4) * -700, (5, 1))
        inclined = solar_exposure(dates, static, True)
        np.testing.assert_array_equal(inclined[0], np.zeros_like(inclined[0]))
        self.assertGreater(inclined[1, ..., 0].mean(), horizontal[1, ..., 0].mean())
        self.assertLess(inclined[2, ..., 0].mean(), horizontal[2, ..., 0].mean())
