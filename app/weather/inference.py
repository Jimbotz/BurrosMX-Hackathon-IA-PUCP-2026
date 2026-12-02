"""Inferencia: interfaz `ModeloMeteo` intercambiable, ensamble R13 (Corrida12) con carga única y perezosa,
datos estáticos validados y validación de entradas/salidas (dimensiones, unidades, orientación)."""
import hashlib
import importlib
import json
import logging
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ROOT, config

if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))      # modelo*.py viven en la raíz del repositorio

LOG = logging.getLogger(__name__)
VARS = ('RH', 'T', 'U', 'V')
GFS_FORMA, WRF_FORMA = (17, 13, 4), (70, 35, 4)


class ErrorEntrada(ValueError):
    """Entrada GFS con forma, unidades, horas o valores inválidos."""


# ---- datos estáticos -----------------------------------------------------------------------------------------
_ESTATICO, _ESTATICO_LOCK = {}, threading.Lock()


def estatico(data_dir=None):
    """static.npz (dem y coordenadas de ambas grillas), cargado una vez y con la orientación verificada."""
    ruta = Path(data_dir or config().data_dir) / 'static.npz'
    with _ESTATICO_LOCK:
        if ruta not in _ESTATICO:
            if not ruta.is_file():
                raise FileNotFoundError('Instala data/static.npz de la competencia para ejecutar el modelo.')
            st = dict(np.load(ruta, allow_pickle=False))
            validar_estatico(st)
            _ESTATICO[ruta] = st
        return _ESTATICO[ruta]


def validar_estatico(st):
    import gfs_forecast as G
    if st['dem'].shape != WRF_FORMA[:2]: raise ErrorEntrada(f"dem con forma {st['dem'].shape}, se esperaba (70, 35).")
    if len(st['gfs_lats']) != 17 or len(st['gfs_lons']) != 13: raise ErrorEntrada('Grilla GFS de static.npz con tamaño inesperado.')
    if not st['gfs_lats'][0] > st['gfs_lats'][-1]: raise ErrorEntrada('GFS: la fila 0 debe ser el norte.')
    if not (np.diff(st['wrf_lats']) > 0).all(): raise ErrorEntrada('WRF/DEM: la fila 0 debe ser el sur (latitudes crecientes).')
    if not ((np.diff(st['wrf_lons']) > 0).all() and (np.diff(st['gfs_lons']) > 0).all()):
        raise ErrorEntrada('La columna 0 debe ser el oeste en ambas grillas.')
    # La descarga en vivo usa la grilla de gfs_forecast: debe coincidir con la del entrenamiento (sin desplazamientos)
    if np.abs(st['gfs_lats'] - G.LATS).max() > 1e-4 or np.abs(st['gfs_lons'] - G.LONS).max() > 1e-4:
        raise ErrorEntrada('La grilla de gfs_forecast no coincide con la de static.npz.')


def validar_entrada(X, t):
    """X (n,17,13,4) en RH %, T K, U, V m/s; t 'YYYYMMDDHH' UTC estrictamente creciente."""
    X = np.asarray(X); t = np.asarray(t).astype(str)
    if X.ndim != 4 or X.shape[1:] != GFS_FORMA: raise ErrorEntrada(f'GFS con forma {X.shape}, se esperaba (n, 17, 13, 4).')
    if len(t) != len(X) or len(X) == 0: raise ErrorEntrada('El número de horas no coincide con X o está vacío.')
    if not all(len(s) == 10 and s.isdigit() for s in t): raise ErrorEntrada("Horas fuera del formato 'YYYYMMDDHH' UTC.")
    h = horas_absolutas(t)
    if not (np.diff(h) > 0).all(): raise ErrorEntrada('Las horas deben ser estrictamente crecientes y sin duplicados.')
    if not np.isfinite(X).all(): raise ErrorEntrada('El GFS contiene valores no finitos.')
    rh, T, uv = X[..., 0], X[..., 1], X[..., 2:]
    if rh.min() < -0.5 or rh.max() > 100.5: raise ErrorEntrada('RH fuera de 0–100 %.')
    if T.min() < 180 or T.max() > 340: raise ErrorEntrada('T fuera de 180–340 K (¿se pasó en °C?).')
    if np.abs(uv).max() > 80: raise ErrorEntrada('Viento fuera de ±80 m/s.')
    return X.astype(np.float32), t


def validar_salida(P, n):
    if P.shape != (n,) + WRF_FORMA: raise RuntimeError(f'El modelo devolvió {P.shape}, se esperaba ({n}, 70, 35, 4).')
    if not np.isfinite(P).all(): raise RuntimeError('El modelo devolvió valores no finitos.')


def horas_absolutas(t):
    """'YYYYMMDDHH' -> horas desde 1970 (enteros), para continuidad y márgenes."""
    return np.array([np.datetime64(f'{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}', 'h').astype(np.int64) for s in np.asarray(t).astype(str)])


def contexto_completo(t, pasado=None, futuro=None, init=None):
    """Máscara (n,) de horas cuyo contexto completo (lags ±3 h con medias de ±12 h y las 00 UTC del día con su media)
    está dentro de los datos sin huecos. Las horas sin contexto completo usarían rellenos del modelo: no se muestran."""
    from .config import CONTEXTO_FUTURO_H, CONTEXTO_INIT_H, CONTEXTO_PASADO_H
    pasado = CONTEXTO_PASADO_H if pasado is None else pasado
    futuro = CONTEXTO_FUTURO_H if futuro is None else futuro
    init = CONTEXTO_INIT_H if init is None else init
    h = horas_absolutas(t)
    if not len(h): return np.zeros(0, bool)
    # inicio del tramo continuo al que pertenece cada hora
    corte = np.r_[True, np.diff(h) != 1]; tramo = np.cumsum(corte) - 1
    ini = h[corte][tramo]; fin = h[np.r_[corte[1:], True]][tramo]
    d0 = h - h % 24
    return (np.minimum(h - pasado, d0 - init) >= ini) & (h + futuro <= fin)


# ---- modelos ---------------------------------------------------------------------------------------------------
@dataclass
class Prediccion:
    media: np.ndarray          # (n,70,35,4) RH %, T K, U, V m/s ; fila 0 = sur
    desv: np.ndarray           # (n,70,35,4) dispersión entre familias (no es una probabilidad calibrada)
    segundos: float


class ModeloMeteo(ABC):
    """Contrato que consumen el servicio y los endpoints. Un modelo nuevo (p. ej. el final de Kaggle) solo debe
    implementar esto y registrarse en models/registry.json."""
    id: str

    @property
    @abstractmethod
    def version(self): ...

    @abstractmethod
    def cargar(self): ...

    @abstractmethod
    def predecir(self, X, t) -> Prediccion: ...

    @abstractmethod
    def info(self) -> dict: ...


def _sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class EnsambleFamilias(ModeloMeteo):
    """Promedio simple de familias; cada familia es la media de sus miembros (contrato de quema_segura.ensamble)."""
    def __init__(self, id, spec, raiz=ROOT, st=None, hilos=None):
        self.id, self.spec = id, spec
        self.carpeta = (Path(raiz) / spec['carpeta']) if not Path(spec['carpeta']).is_absolute() else Path(spec['carpeta'])
        self.familias = {f: list(ms) for f, ms in spec['familias'].items()}
        self._st, self._hilos = st, hilos
        self._redes, self._lock, self._inferir = None, threading.Lock(), threading.Lock()
        self._version, self.carga_s, self.cargas = None, None, 0
        modulo, clase = spec.get('cargador', 'modelo_r12.Corrida12').rsplit('.', 1)
        self._cargador = (modulo, clase)

    def miembros(self): return [m for ms in self.familias.values() for m in ms]

    @property
    def version(self):
        """Identificador derivado de los archivos (pesos, estadísticas, configuración) sin cargar torch."""
        if self._version is None:
            h = hashlib.sha256()
            for m in sorted(self.miembros()):
                for f in ('model.pt', 'stats.npz', 'args.json'):
                    h.update(f'{m}/{f}:{_sha256(self.carpeta / m / f)}'.encode())
            self._version = f'{self.id}-{h.hexdigest()[:12]}'
        return self._version

    def cargado(self): return self._redes is not None

    def cargar(self):
        if self._redes is not None: return self._redes
        with self._lock:                                   # doble comprobación: una sola carga aunque haya concurrencia
            if self._redes is None:
                import torch
                torch.set_num_threads(self._hilos or config().torch_threads)
                cls = getattr(importlib.import_module(self._cargador[0]), self._cargador[1])
                st = self._st if self._st is not None else estatico()
                t0 = time.time()
                faltan = [m for m in self.miembros() if not (self.carpeta / m / 'model.pt').is_file()]
                if faltan: raise FileNotFoundError(f'Faltan pesos del modelo {self.id}: {", ".join(faltan)} en {self.carpeta}.')
                self._redes = {f: [cls(self.carpeta / m, st=st, dev='cpu') for m in ms] for f, ms in self.familias.items()}
                self.carga_s, self.cargas = round(time.time() - t0, 3), self.cargas + 1
                LOG.info('Modelo %s cargado en %.2f s', self.version, self.carga_s)
        return self._redes

    def predecir(self, X, t):
        X, t = validar_entrada(X, t)
        redes = self.cargar()
        with self._inferir:                                # una inferencia a la vez: acota CPU y RAM
            t0 = time.time()
            P = np.stack([np.mean([m.predecir(X, t) for m in ms], 0) for ms in redes.values()])
            media, desv = P.mean(0), P.std(0)
            seg = time.time() - t0
        validar_salida(media, len(X))
        return Prediccion(media.astype(np.float32), desv.astype(np.float32), seg)

    def info(self):
        return dict(id=self.id, version=self.version, clase='ensamble_familias', descripcion=self.spec.get('descripcion'),
                    familias=self.familias, n_familias=len(self.familias), n_miembros=len(self.miembros()),
                    cargado=self.cargado(), carga_s=self.carga_s, metricas_declaradas=self.spec.get('metricas_declaradas'))


CLASES = {'ensamble_familias': EnsambleFamilias}


def desde_registro(registro=None, id=None, **kw):
    cfg = config()
    reg = json.loads(Path(registro or cfg.registry).read_text())
    id = id or cfg.modelo or reg['activo']
    if id not in reg['modelos']: raise KeyError(f'Modelo {id!r} no está en el registro.')
    spec = reg['modelos'][id]
    return CLASES[spec['clase']](id, spec, **kw)
