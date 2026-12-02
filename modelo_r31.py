"""Potential clear-sky direct illumination from timestamp and official terrain."""
import numpy as np
import pandas as pd


def solar_exposure(times, static, terrain_adjusted):
    """Instantaneous and recent illumination on horizontal or local surfaces."""
    dates = pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H")
    latitude = np.deg2rad(static["wrf_lats"])[None, :, None]
    longitude = static["wrf_lons"][None, None, :]
    if terrain_adjusted:
        north_step = 111200 * np.diff(static["wrf_lats"]).mean()
        east_step = 111200 * np.cos(latitude.mean()) * np.diff(static["wrf_lons"]).mean()
        slope_north, slope_east = np.gradient(static["dem"], north_step, east_step)
        length = np.sqrt(1 + slope_north ** 2 + slope_east ** 2)

    def illumination(stamps):
        # https://gml.noaa.gov/grad/solcalc/solareqns.PDF
        hours = stamps.hour.to_numpy()
        year_days = 365 + stamps.is_leap_year.astype(int)
        angle = 2 * np.pi / year_days * (stamps.day_of_year.to_numpy() - 1 + (hours - 12) / 24)
        equation = 229.18 * (.000075 + .001868 * np.cos(angle) - .032077 * np.sin(angle)
                            - .014615 * np.cos(2 * angle) - .040849 * np.sin(2 * angle))
        declination = (.006918 - .399912 * np.cos(angle) + .070257 * np.sin(angle)
                       - .006758 * np.cos(2 * angle) + .000907 * np.sin(2 * angle)
                       - .002697 * np.cos(3 * angle) + .00148 * np.sin(3 * angle))[:, None, None]
        angle = np.deg2rad((hours * 60 + equation)[:, None, None] / 4 + longitude - 180)
        up = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(declination) * np.cos(angle)
        if not terrain_adjusted:
            return up.clip(0, 1).astype(np.float32)
        east = -np.cos(declination) * np.sin(angle)
        north = np.cos(latitude) * np.sin(declination) - np.sin(latitude) * np.cos(declination) * np.cos(angle)
        incidence = (up - slope_east * east - slope_north * north) / length
        return np.where(up > 0, incidence.clip(0, 1), 0).astype(np.float32)

    current = illumination(dates)
    recent = (current + illumination(dates - pd.Timedelta(hours=2))
              + illumination(dates - pd.Timedelta(hours=4))) / 3
    return np.stack((current, recent), axis=-1)
