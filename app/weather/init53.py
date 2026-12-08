"""INIT53, el modelo enviado a Kaggle (0.52746 en el leaderboard público), en la parte que hoy se puede ejecutar.

INIT53 = FUSION41 (ensamble neuronal) + correctores congelados (models/init53/init53_inference.py). Los checkpoints de
FUSION41 aún no están en el repositorio: NO hay INIT53 en vivo. Lo que sí corre aquí son los correctores reales sobre la
salida archivada de FUSION41 del 15 jul 2024 (8 horas, cada 3 h: las que evalúa Kaggle), con el GFS oficial de test.npz.
El resultado reproduce la submission (error < 1e-7, ver tests/weather/test_init53.py) y alimenta
/api/meteo/grid?model=init53. El pronóstico en vivo sigue con el modelo activo del registro (R13 provisional).
"""
import hashlib
import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import ROOT, config

CARPETA = ROOT / 'models' / 'init53'
ARCHIVO = CARPETA / 'archivo_15jul2024.npz'
ID = 'init53'
NOMBRE = 'INIT53 · modelo enviado a Kaggle'
KAGGLE_PUBLICO = 0.52746
FUENTE = 'GFS oficial de la competencia → FUSION41 archivada + correctores INIT53'
AVISO = ('Modelo de Kaggle (INIT53) con el GFS oficial del 15 jul 2024: la salida archivada de FUSION41 pasa por los '
         'correctores INIT53 en este servidor. No es un pronóstico actual: INIT53 en vivo espera los checkpoints de FUSION41.')


def horas():
    """Horas 'YYYYMMDDHH' (UTC) del archivo, sin ejecutar nada."""
    with np.load(ARCHIVO, allow_pickle=False) as a: return a['times'].astype(str)


@lru_cache(maxsize=1)
def archivo():
    """{t, ia (8,70,35,4) RH %, T K, U, V m/s con fila 0 = sur, version}. Los correctores corren una vez por proceso."""
    spec = importlib.util.spec_from_file_location('init53_inference', CARPETA / 'init53_inference.py')
    assert spec and spec.loader
    codigo = importlib.util.module_from_spec(spec); spec.loader.exec_module(codigo)
    data = Path(config().data_dir)
    with np.load(ARCHIVO, allow_pickle=False) as a: t, base = a['times'].astype(str), a['fusion41']
    with np.load(data / 'test.npz', allow_pickle=False) as d: tt, X = d['times'].astype(str), d['X']
    pos = {s: k for k, s in enumerate(tt)}
    faltan = [s for s in t if s not in pos]
    if faltan: raise ValueError(f'test.npz no tiene las horas del archivo INIT53: {faltan}')
    ia = codigo.Corrector(CARPETA, 'init53', static=data / 'static.npz').apply(X[[pos[s] for s in t]], t, base)
    # Identidad: código, manifiestos (fijan el SHA256 de los pesos de los correctores, que Corrector verifica) y archivo.
    h = hashlib.sha256()
    for f in ('init53_inference.py', 'init53_export_manifest.json', 'init52_export_manifest.json', ARCHIVO.name):
        h.update((CARPETA / f).read_bytes())
    return dict(t=t, ia=ia, version=f'{ID}-{h.hexdigest()[:12]}')
