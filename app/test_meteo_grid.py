"""Regression checks for the separate SAR grid contract."""
from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import patch

import numpy as np

from senderismo import ARCHIVE, SAR_MODEL_VERSION, grid_query, weather_grid


class TestMeteoGrid(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 2, 13, tzinfo=timezone.utc)
        self.query = dict(
            mode=['historico'], source=['gfs'], variable=['wind_speed_mps'],
            time=['2024-07-15T00:00:00-05:00'],
        )

    def test_historical_hour_with_local_offset(self):
        result = grid_query(self.query, self.now)
        self.assertEqual(result, ('historico', 'gfs', 'wind_speed_mps', ARCHIVE, ARCHIVE))
        self.assertEqual(result[3].tzinfo, timezone.utc)

    def test_invalid_parameters_do_not_reach_inference(self):
        for edits in (
            {'source': ['demo']}, {'mode': ['vivo', 'historico']}, {'variable': []},
            {'time': ['2024-07-15T05:00:00']}, {'time': ['2024-07-15T05:01:00Z']},
            {'time': ['2024-07-14T05:00:00Z']},
        ):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                grid_query({**self.query, **edits}, self.now)

    def test_live_window_keeps_an_in_progress_query_across_the_hour(self):
        previous = self.now - timedelta(hours=1)
        params = {**self.query, 'mode':['vivo'], 'time':[previous.isoformat()]}
        self.assertEqual(grid_query(params, self.now)[-2:], (previous, previous))
        future = self.now + timedelta(hours=24)
        params['time'] = [future.isoformat()]
        self.assertEqual(grid_query(params, self.now)[-2:], (future, self.now))

    @patch('senderismo.forecast')
    def test_native_grids_physical_units_and_missing_cells(self, forecast):
        static = {
            'wrf_lats': np.array([-9.3, -9.27]), 'wrf_lons': np.array([-77.6, -77.57]),
            'gfs_lats': np.array([-9.25, -9.5]), 'gfs_lons': np.array([-77.75, -77.5, -77.25]),
        }
        ia, gfs = np.zeros((2, 2, 2, 4)), np.zeros((2, 2, 3, 4))
        ia[..., 0] = [[80., 110.], [np.nan, 50.]]
        ia[..., 1] = 280.15
        gfs[0, ..., 2:] = [3., 4.]
        gfs[1, ..., 2:] = [5., 12.]
        forecast.return_value = ia, None, gfs, static, {'aviso': 'Caché antigua', 'fuente': 'NOAA GFS'}

        field = weather_grid('historico', 'ia', 'temperature_c', ARCHIVE, ARCHIVE)
        self.assertEqual(field['values'][0][0], 7.)
        self.assertEqual(field['meta']['model_version'], SAR_MODEL_VERSION)
        self.assertEqual(field['meta']['resolution_km'], 3)
        self.assertTrue(field['meta']['stale'])
        humidity = weather_grid('historico', 'ia', 'humidity_pct', ARCHIVE, ARCHIVE)
        self.assertEqual(humidity['values'], [[80., None], [None, 50.]])
        json.dumps(humidity, allow_nan=False)

        valid_at = ARCHIVE + timedelta(hours=1)
        wind = weather_grid('historico', 'gfs', 'wind_speed_mps', valid_at, ARCHIVE)
        self.assertEqual(wind['values'], [[13.] * 3] * 2)
        self.assertEqual(wind['latitudes'], [-9.25, -9.5])
        self.assertEqual(wind['meta']['resolution_km'], 27)
        self.assertFalse(wind['meta']['interpolated'])
        self.assertEqual(wind['meta']['time'], '2024-07-15T06:00:00Z')
        forecast.assert_called_with('historico', ARCHIVE)
