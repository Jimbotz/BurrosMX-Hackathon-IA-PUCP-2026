import unittest

import numpy as np

from r15_objectives import same_cycle_successors


class TestDailySuccessors(unittest.TestCase):
    def test_skips_missing_times_and_never_crosses_day_or_fit_boundary(self):
        dates = ["2024060121", "2024060200", "2024060203", "2024060204", "2024060207", "2024060210"]
        fit = [True, True, True, True, False, True]
        np.testing.assert_array_equal(same_cycle_successors(dates, fit), [-1, 2, -1, -1, -1, -1])
