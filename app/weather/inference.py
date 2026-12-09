"""Inferencia: contrato `ModeloMeteo` intercambiable, modelo descrito por manifiesto (adaptadores de carga +
estrategia de combinación; el provisional es el R13 compacto con Corrida12), carga única y perezosa, selección y
activación desde models/registry.json, datos estáticos validados y validación de entradas/salidas.

Ver docs/MODEL_INTEGRATION.md (registro, manifiestos, adaptadores, combinación, activación y recuperación)."""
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


class ModeloNoDisponible(RuntimeError):
    """El modelo seleccionado no se puede usar (no registrado, plantilla, activación rechazada, artefactos inválidos o
    fallo de carga/inferencia). Los endpoints lo traducen a 503 model_unavailable con el motivo."""


class ModeloNoRegistrado(ModeloNoDisponible, KeyError):
    def __str__(self): return RuntimeError.__str__(self)


class ActivacionRechazada(ModeloNoDisponible):
    """El modelo existe pero no puede activarse (plantilla, sin autorización o validación estática fallida)."""


class EnsambleFamilias(ModeloMeteo):
    """Modelo descrito por un manifiesto: un adaptador por miembro (carga) y una estrategia de combinación.
    Con la entrada del R13 compacto (sin «combinacion») es el promedio de familias de las fases 1–5, bit a bit."""
    def __init__(self, id, spec, raiz=ROOT, st=None, hilos=None, data_dir=None):
        from . import combinacion as K, manifiesto as M
        self.id, self.spec, self.raiz, self._data_dir = id, spec, Path(raiz), data_dir
        self._miembros, self.familias = M.resolver(spec, raiz)
        self.carpeta = (self.raiz / spec['carpeta']) if spec.get('carpeta') and not Path(spec['carpeta']).is_absolute() \
            else (Path(spec['carpeta']) if spec.get('carpeta') else None)
        self.estrategia = K.crear(spec.get('combinacion'), self.miembros(), self.familias)
        self._st, self._hilos = st, hilos
        self._redes, self._lock, self._inferir = None, threading.Lock(), threading.Lock()
        self._version, self.carga_s, self.cargas = None, None, 0
        self.respaldo_de = None                            # dict(solicitado, motivo) si se activó como respaldo explícito

    def miembros(self): return [m.nombre for m in self._miembros]

    def faltantes(self):
        """Miembros sin alguno de sus artefactos (sin cargar nada)."""
        from . import adaptadores as A
        return [m.nombre for m in self._miembros if A.crear(m.nombre, m.carpeta, m.spec).faltan_artefactos()]

    def _dir_datos(self): return self._data_dir or config().data_dir

    @property
    def version(self):
        """`<id>-<huella[:12]>`: huella de inferencia (pesos, stats, config, static.npz, código, combinación,
        preprocesado). No incluye documentación ni métricas. Se calcula sin cargar torch."""
        if self._version is None:
            from . import manifiesto as M
            self._version = f'{self.id}-{M.huella(self.spec, self.raiz, self._dir_datos())[:12]}'
        return self._version

    def version_pesos(self):
        from . import manifiesto as M
        try: return f'{self.id}-{M.huella_pesos_legada(self._miembros)}'
        except (FileNotFoundError, OSError): return None

    def validar(self, hashes=True):
        from . import manifiesto as M
        return M.validar(self.id, self.spec, self.raiz, self._dir_datos(), hashes=hashes)

    def cargado(self): return self._redes is not None

    def cargar(self):
        if self._redes is not None: return self._redes
        with self._lock:                                   # doble comprobación: una sola carga aunque haya concurrencia
            if self._redes is None:
                from . import adaptadores as A
                inf = self.validar()                       # existencia, sha256, dependencias, contrato: antes de cargar
                if not inf.ok:
                    raise ModeloNoDisponible(f'El modelo {self.id} no supera la validación previa: '
                                             + '; '.join(e['mensaje'] for e in inf.errores))
                if not inf.comprobaciones.get('hashes_verificados'):   # nunca checkpoints de procedencia desconocida
                    raise ModeloNoDisponible(f'El modelo {self.id} tiene artefactos sin sha256 declarado y verificado: no se cargan.')
                import torch
                torch.set_num_threads(self._hilos or config().torch_threads)
                st = self._st if self._st is not None else estatico(self._data_dir)
                t0 = time.time()
                cargados = {}
                for m in self._miembros:
                    ad = A.crear(m.nombre, m.carpeta, m.spec); ad.cargar(st, dev='cpu'); cargados[m.nombre] = ad
                self._adaptadores = cargados
                self._redes = {f: [cargados[m] for m in ms] for f, ms in self.familias.items()}
                self.carga_s, self.cargas = round(time.time() - t0, 3), self.cargas + 1
                LOG.info('Modelo %s cargado en %.2f s', self.version, self.carga_s)
        return self._redes

    def predecir(self, X, t):
        X, t = validar_entrada(X, t)
        self.cargar()
        req = self.estrategia.requiere
        dem = estatico(self._data_dir)['dem'] if 'dem' in req else None
        with self._inferir:                                # una inferencia a la vez: acota CPU y RAM
            t0 = time.time()
            preds = [self._adaptadores[m].predecir(X, t) for m in self.miembros()]
            for m, p in zip(self.miembros(), preds):
                if p.shape != (len(X),) + WRF_FORMA: raise RuntimeError(f'El miembro {m} devolvió {p.shape}.')
            media, desv = self.estrategia.combinar(preds, X=X, t=t, dem=dem)
            seg = time.time() - t0
        validar_salida(media, len(X))
        return Prediccion(media.astype(np.float32), desv.astype(np.float32), seg)

    def info(self):
        from . import adaptadores as A
        s = self.spec
        try: version = self.version
        except OSError: version = None                     # artefacto ausente: el status lo informa sin fallar
        return dict(id=self.id, nombre=s.get('nombre', self.id), version=version, version_pesos=self.version_pesos(),
                    estado=s.get('estado'), clase=s.get('clase', 'ensamble_familias'), descripcion=s.get('descripcion'),
                    familias=self.familias, n_familias=len(self.familias), n_miembros=len(self.miembros()),
                    adaptadores=sorted({A.crear(m.nombre, m.carpeta, m.spec).nombre for m in self._miembros}),
                    combinacion=self.estrategia.nombre, cargado=self.cargado(), carga_s=self.carga_s,
                    metricas_verificadas=s.get('metricas_verificadas'), validacion=s.get('validacion'),
                    kaggle=s.get('kaggle'), referencia_historica=s.get('referencia_historica'), respaldo_de=self.respaldo_de,
                    metricas_declaradas=None)                # OBSOLETO (fase 6B): ver metricas_verificadas / referencia_historica


EnsambleModelo = EnsambleFamilias
from .init53_vivo import MotorINIT53   # noqa: E402 (importa de este módulo)
CLASES = {'ensamble_familias': EnsambleFamilias, 'ensamble': EnsambleFamilias, 'motor_init53': MotorINIT53}


def instanciar(id, spec, raiz=ROOT, **kw):
    """Instancia de la clase que declara el manifiesto (sin validar ni cargar pesos)."""
    return CLASES[spec.get('clase', 'ensamble_familias')](id, spec, raiz=raiz, **kw)


def _construir(reg, id, raiz, **kw):
    from . import manifiesto as M
    if id not in reg['modelos']: raise ModeloNoRegistrado(f'El modelo {id!r} no está en el registro.')
    try: spec = M.cargar_spec(reg['modelos'][id], raiz)
    except (OSError, ValueError) as e: raise ActivacionRechazada(f'Manifiesto de {id!r} ilegible o no autorizado: {e}') from e
    motivos = M.motivos_activacion(spec, raiz=raiz)
    if motivos:
        raise ActivacionRechazada(f'{id!r} no puede activarse: ' + '; '.join(motivos) + '. Valida con '
                                  'python -m weather.validar_modelo y autoriza explícitamente en el registro.')
    clase = spec.get('clase', 'ensamble_familias')
    if clase not in CLASES: raise ActivacionRechazada(f'Clase de modelo desconocida para {id!r}: {clase!r}.')
    try: m = CLASES[clase](id, spec, raiz=raiz, **kw)
    except (ValueError, KeyError, TypeError, OSError) as e: raise ActivacionRechazada(f'Manifiesto de {id!r} inválido: {e}') from e
    inf = m.validar()
    if not inf.ok:
        raise ActivacionRechazada(f'{id!r} no supera la validación estática: ' + '; '.join(e['mensaje'] for e in inf.errores))
    motivos = M.motivos_activacion(spec, m.version, raiz=raiz)
    if motivos: raise ActivacionRechazada(f'{id!r} no puede activarse: ' + '; '.join(motivos))
    return m


def desde_registro(registro=None, id=None, raiz=ROOT, respaldo=None, **kw):
    """Modelo seleccionado: `id` > ANDESGUARD_MODEL > «activo» del registro. Valida antes de devolverlo (archivos,
    sha256, dependencias, contrato, combinación) y NUNCA cambia de modelo en silencio: si falla, lanza
    ModeloNoDisponible. Solo con un respaldo explícito (`respaldo` o ANDESGUARD_MODEL_FALLBACK) devuelve ese otro
    modelo, marcado con `respaldo_de` para que su identidad y el motivo salgan en /api/meteo/status y en los logs."""
    from . import manifiesto as M
    cfg = config()
    try: reg = M.leer_registro(registro or cfg.registry)
    except (OSError, ValueError) as e: raise ModeloNoDisponible(f'Registro de modelos ilegible: {e}') from e
    id = id or cfg.modelo or reg.get('activo')
    if not id: raise ModeloNoDisponible('No hay modelo activo en el registro ni en ANDESGUARD_MODEL.')
    respaldo = respaldo if respaldo is not None else cfg.modelo_respaldo
    try:
        return _construir(reg, id, raiz, **kw)
    except ModeloNoDisponible as e:
        if not respaldo or respaldo == id: raise
        LOG.error('Modelo %s rechazado (%s); se usa el RESPALDO explícito %s', id, e, respaldo)
        m = _construir(reg, respaldo, raiz, **kw)
        m.respaldo_de = dict(solicitado=id, motivo=str(e))
        return m
