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


# ---- polígonos (sectores) ------------------------------------------------------------------------------------
# Geometría plana en grados (lon, lat). Las áreas en km² usan la aproximación equirectangular local
# (1° de latitud = 111,32 km, 1° de longitud = 111,32·cos(lat) km); en el dominio (−10,3°…−8,4°) el factor
# cos(lat) varía menos de 0,5 %. Mismo criterio de recorte por celdas que sar/sector-weather.mjs.
KM_POR_GRADO = 111.32


def bordes(c):
    """Bordes de celda a partir de los centros (puntos medios; media celda hacia afuera en los extremos)."""
    c = np.asarray(c, float)
    return np.r_[c[0] - (c[1] - c[0]) / 2, (c[:-1] + c[1:]) / 2, c[-1] + (c[-1] - c[-2]) / 2]


def area_plana(p):
    """Área (grados², sin signo) de un anillo [(lon, lat), …] sin el punto de cierre (fórmula del polígono)."""
    if len(p) < 3: return 0.0
    a = np.asarray(p, float); x, y = a[:, 0] - a[0, 0], a[:, 1] - a[0, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))) / 2


def recortar(p, eje, limite, mayor):
    """Sutherland–Hodgman contra un semiplano (eje 0 = lon, 1 = lat). Válido también para anillos cóncavos: el
    resultado puede tener aristas degeneradas, pero su área es exacta."""
    out, n = [], len(p)
    dentro = (lambda a: a[eje] >= limite) if mayor else (lambda a: a[eje] <= limite)
    for k in range(n):
        a, b = p[k], p[(k + 1) % n]; da, db = dentro(a), dentro(b)
        if da: out.append(a)
        if da != db:
            t = (limite - a[eje]) / (b[eje] - a[eje])
            c = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]; c[eje] = limite
            out.append(tuple(c))
    return out


def autointerseccion(p):
    """True si dos aristas no contiguas del anillo se cruzan (prueba vectorizada de orientaciones)."""
    a = np.asarray(p, float); n = len(a)
    if n < 4: return False
    b = np.roll(a, -1, axis=0)

    def orient(p0, p1, q):          # signo del producto cruz (p1 − p0) × (q − p0), con broadcasting
        return np.sign((p1[..., 0] - p0[..., 0]) * (q[..., 1] - p0[..., 1]) - (p1[..., 1] - p0[..., 1]) * (q[..., 0] - p0[..., 0]))
    A, B, C, D = a[:, None], b[:, None], a[None, :], b[None, :]
    cruce = (orient(A, B, C) * orient(A, B, D) < 0) & (orient(C, D, A) * orient(C, D, B) < 0)
    i, j = np.triu_indices(n, 2)
    contiguas = (i == 0) & (j == n - 1)
    return bool(cruce[i, j][~contiguas].any())


def dentro_de(puntos, anillo):
    """Máscara de puntos estrictamente dentro de un anillo (paridad de cruces, vectorizado)."""
    P = np.asarray(puntos, float); R = np.asarray(anillo, float); S = np.roll(R, -1, axis=0)
    x, y = P[:, None, 0], P[:, None, 1]
    cruza = ((R[None, :, 1] > y) != (S[None, :, 1] > y))
    with np.errstate(divide='ignore', invalid='ignore'):
        xc = R[None, :, 0] + (y - R[None, :, 1]) * (S[None, :, 0] - R[None, :, 0]) / (S[None, :, 1] - R[None, :, 1])
    return ((cruza & (x < xc)).sum(1) % 2) == 1


def superposicion(anillos, lats, lons):
    """Área (grados²) de intersección de un polígono (anillo exterior + huecos) con cada celda de una grilla de
    latitudes y longitudes crecientes. Devuelve (filas, columnas, area_grados2) de las celdas con intersección > 0.
    Recorta primero por franjas de latitud y luego por columnas: coste ~ (filas + celdas tocadas) × vértices."""
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    if not ((np.diff(lats) > 0).all() and (np.diff(lons) > 0).all()):
        raise ValueError('superposicion requiere ejes crecientes (fila 0 = sur, columna 0 = oeste).')
    ye, xe = bordes(lats), bordes(lons)
    acum = {}
    for signo, anillo in [(1.0, anillos[0])] + [(-1.0, h) for h in anillos[1:]]:
        a = np.asarray(anillo, float)
        filas = np.where((ye[1:] > a[:, 1].min()) & (ye[:-1] < a[:, 1].max()))[0]
        for i in filas:
            franja = recortar(recortar(anillo, 1, ye[i], True), 1, ye[i + 1], False)
            if len(franja) < 3: continue
            fx = [q[0] for q in franja]
            for j in np.where((xe[1:] > min(fx)) & (xe[:-1] < max(fx)))[0]:
                q = recortar(recortar(franja, 0, xe[j], True), 0, xe[j + 1], False)
                ar = area_plana(q)
                if ar > 0: acum[(int(i), int(j))] = acum.get((int(i), int(j)), 0.0) + signo * ar
    total = area_plana(anillos[0])
    celdas = sorted(k for k, v in acum.items() if v > total * 1e-9)
    if not celdas: return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    f, c = map(np.array, zip(*celdas))
    return f, c, np.array([acum[k] for k in celdas])


def km2(area_grados2, lat):
    """Grados² -> km² con el factor cos(lat) de la latitud indicada (escalar o array)."""
    return np.asarray(area_grados2) * KM_POR_GRADO ** 2 * np.cos(np.radians(lat))
