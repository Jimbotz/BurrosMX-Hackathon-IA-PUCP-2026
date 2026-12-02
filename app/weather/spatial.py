"""Geometría de las grillas (WGS84). WRF/DEM 70×35: fila 0 = sur; GFS 17×13: fila 0 = norte; columna 0 = oeste.
Base para puntos, grilla y sectores de las fases siguientes."""
import numpy as np

from .inference import estatico


def ejes_ia():
    st = estatico(); return st['wrf_lats'].astype(float), st['wrf_lons'].astype(float)      # latitudes crecientes (sur -> norte)


def ejes_gfs():
    st = estatico(); return st['gfs_lats'].astype(float), st['gfs_lons'].astype(float)      # latitudes decrecientes (norte -> sur)


def dominio_ia():
    """(oeste, sur, este, norte) del dominio de 3 km, incluyendo media celda en los bordes."""
    la, lo = ejes_ia(); dla, dlo = abs(la[1] - la[0]) / 2, abs(lo[1] - lo[0]) / 2
    return lo.min() - dlo, la.min() - dla, lo.max() + dlo, la.max() + dla


def celda_ia(lat, lon):
    """Celda (i, j) más cercana de la grilla de 3 km o None si el punto cae fuera del dominio (mismo criterio que riesgo.celda)."""
    from riesgo import celda
    la, lo = ejes_ia()
    return celda(lat, lon, la, lo)
