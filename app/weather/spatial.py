"""Geometría de las grillas (WGS84). WRF/DEM 70×35: fila 0 = sur; GFS 17×13: fila 0 = norte; columna 0 = oeste.
Base para puntos, grilla y sectores."""
import math

import numpy as np

from .inference import estatico

RADIO_TIERRA_KM = 6371.0088


def ejes_ia():
    st = estatico(); return st['wrf_lats'].astype(float), st['wrf_lons'].astype(float)      # latitudes crecientes (sur -> norte)


def ejes_gfs():
    st = estatico(); return st['gfs_lats'].astype(float), st['gfs_lons'].astype(float)      # latitudes decrecientes (norte -> sur)


def _dominio(la, lo):
    dla, dlo = abs(la[1] - la[0]) / 2, abs(lo[1] - lo[0]) / 2
    return lo.min() - dlo, la.min() - dla, lo.max() + dlo, la.max() + dla


def dominio_ia():
    """(oeste, sur, este, norte) del dominio de 3 km, incluyendo media celda en los bordes."""
    return _dominio(*ejes_ia())


def dominio_gfs():
    """(oeste, sur, este, norte) de la grilla GFS de 0,25°, incluyendo media celda (0,125°) en los bordes."""
    return _dominio(*ejes_gfs())


def celda_ia(lat, lon):
    """Celda (i, j) más cercana de la grilla de 3 km o None si el punto cae fuera del dominio (mismo criterio que riesgo.celda)."""
    from riesgo import celda
    la, lo = ejes_ia()
    return celda(lat, lon, la, lo)


def celda_gfs(lat, lon):
    """Punto (i, j) más cercano de la grilla GFS nativa (fila 0 = norte) o None fuera de ella (±0,125° en los bordes)."""
    la, lo = ejes_gfs()
    oeste, sur, este, norte = _dominio(la, lo)
    if not (sur <= lat <= norte and oeste <= lon <= este): return None
    return int(np.abs(la - lat).argmin()), int(np.abs(lo - lon).argmin())


def distancia_km(lat1, lon1, lat2, lon2):
    """Distancia de gran círculo (haversine) en km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * RADIO_TIERRA_KM * math.asin(min(1.0, math.sqrt(a)))
