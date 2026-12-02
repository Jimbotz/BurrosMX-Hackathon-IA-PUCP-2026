"""Servicio meteorológico compartido por Senda, QuemaSegura y los futuros endpoints /api/meteo/*.

  datos GFS (vivo: una descarga compartida y en caché; historico: test.npz oficial; archivo: Open-Meteo histórico)
    -> bloque de predicción (una inferencia por contenido GFS y versión del modelo, en caché de memoria y disco)
    -> ventanas por consumidor (rutas, localidades, puntos, grilla, sectores) sin volver a ejecutar el modelo.

Modos: 'vivo' nunca usa datos históricos; 'historico' y 'archivo' se identifican como tales.
"""
import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import cache as C
from .config import FUENTE_ARCHIVO, FUENTE_OFICIAL, FUENTE_VIVO, config
from .inference import ErrorEntrada, contexto_completo, desde_registro, estatico, horas_absolutas, validar_entrada
from .openmeteo import ClienteOpenMeteo, ProveedorError, ProveedorNoDisponible

import gfs_forecast as G

LOG = logging.getLogger(__name__)
MODOS = ('vivo', 'historico', 'archivo')


class ServicioNoDisponible(RuntimeError):
    """No hay datos utilizables (proveedor caído y sin caché que cubra el periodo, o datos incompletos)."""


def stamp(dt):
    """datetime con zona (o ya 'YYYYMMDDHH' UTC) -> 'YYYYMMDDHH' UTC."""
    if isinstance(dt, str): return dt
    if dt.tzinfo is None: raise ValueError('Las horas deben llevar zona horaria (UTC).')
    return dt.astimezone(timezone.utc).strftime('%Y%m%d%H')


def desde_stamp(s):
    return datetime.strptime(s, '%Y%m%d%H').replace(tzinfo=timezone.utc)


def iso(ts):
    return None if ts is None else datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def indices(t, valido, inicio, horas):
    """Índices de [inicio, inicio + horas) (datetime o 'YYYYMMDDHH'): todas presentes, seguidas y con contexto completo."""
    s = inicio if isinstance(inicio, str) else stamp(inicio)
    pos = {k: i for i, k in enumerate(t)}
    if s not in pos: raise ServicioNoDisponible(f'El GFS disponible no incluye la hora {s} UTC.')
    i0 = pos[s]; idx = np.arange(i0, i0 + horas)
    if idx[-1] >= len(t) or (np.diff(horas_absolutas(t[idx])) != 1).any():
        raise ServicioNoDisponible(f'El GFS disponible no cubre {horas} horas seguidas desde {s} UTC.')
    if not valido[idx].all():
        raise ServicioNoDisponible(f'Faltan horas de contexto del GFS para pronosticar {horas} horas desde {s} UTC.')
    return idx


@dataclass
class DatosGFS:
    X: np.ndarray                 # (H,17,13,4) RH %, T K, U, V m/s ; fila 0 = norte
    t: np.ndarray                 # (H,) 'YYYYMMDDHH' UTC
    modo: str
    fuente: str
    clave: str                    # fuente + parámetros + dominio + cobertura
    huella: str                   # contenido exacto (X, t)
    descargado: float = None      # epoch UTC de la descarga (vivo/archivo)
    verificado: float = None      # última vez que se confirmó vigente (descarga o metadatos de corrida)
    corrida: dict = None          # inicialización GFS publicada por Open-Meteo, si se pudo consultar
    parametros: dict = field(default_factory=dict)
    stale: bool = False
    aviso: str = None


@dataclass
class Bloque:
    """Predicción de un tramo de horas. `valido[i]` = la hora i tuvo su contexto completo."""
    modo: str
    fuente: str
    t: np.ndarray
    ia: np.ndarray                # (H,70,35,4) media del ensamble ; fila 0 = sur
    desv: np.ndarray              # (H,70,35,4) dispersión entre familias
    gfs: np.ndarray               # (H,17,13,4) entrada GFS cruda (resolución original)
    valido: np.ndarray            # (H,) bool
    model_version: str
    gfs_clave: str
    gfs_huella: str
    generado: float
    inferencia_s: float
    descargado: float = None
    corrida: dict = None
    stale: bool = False
    aviso: str = None

    def indices(self, inicio, horas):
        return indices(self.t, self.valido, inicio, horas)

    def gfs_3km(self, idx):
        """GFS interpolado bilinealmente a la grilla de 3 km: SOLO para comparación/visualización, no es predicción."""
        from modelo import grid, interp
        return interp(self.gfs[idx], grid(estatico()))

    def meta(self):
        return dict(modo=self.modo, fuente=self.fuente, model_version=self.model_version, generado=iso(self.generado),
                    descargado=iso(self.descargado), corrida=self.corrida, stale=self.stale, aviso=self.aviso,
                    inferencia_s=round(self.inferencia_s, 2), desde=self.t[0], hasta=self.t[-1],
                    horas=len(self.t), horas_validas=int(self.valido.sum()))


class ServicioMeteo:
    def __init__(self, cfg=None, cliente=None, modelo=None, reloj=time.time):
        self.cfg = cfg or config()
        self.cliente = cliente or ClienteOpenMeteo(self.cfg)
        self._modelo, self.reloj = modelo, reloj
        self.disco = C.AlmacenDisco(self.cfg.cache_dir)
        self.bloques = C.LRU(self.cfg.bloques_en_memoria)
        self.vuelos = C.SingleFlight()
        self.stats = Counter()
        self._lock = threading.Lock()
        self._vivo = None               # DatosGFS vigente del modo vivo
        self._oficial = None            # test.npz en memoria
        self._ultimo_error = None

    # ---- modelo ------------------------------------------------------------------------------------------------
    @property
    def modelo(self):
        if self._modelo is None:
            with self._lock:
                if self._modelo is None: self._modelo = desde_registro()
        return self._modelo

    # ---- datos GFS ---------------------------------------------------------------------------------------------
    def clave_vivo(self):
        c = self.cfg
        return C.clave(fuente='open-meteo/forecast', modelo='gfs_global', variables=G.HOURLY, lats=G.LATS.tolist(),
                       lons=G.LONS.tolist(), sin_ajuste_altitud=c.sin_ajuste_altitud, past_hours=c.past_hours, forecast_hours=c.forecast_hours)

    def _empaquetar(self, X, t, modo, fuente, clave, **kw):
        X, t = validar_entrada(X, t)
        return DatosGFS(X, t, modo, fuente, clave, C.huella(X, t.astype('U10')), **kw)

    def datos_oficiales(self):
        if self._oficial is None:
            ruta = Path(self.cfg.data_dir) / 'test.npz'
            if not ruta.is_file():
                raise FileNotFoundError('Para el ejemplo histórico instala data/test.npz de la competencia.')
            with np.load(ruta, allow_pickle=False) as d:
                X, t = d['X'], d['times'].astype(str)
            self._oficial = self._empaquetar(X, t, 'historico', FUENTE_OFICIAL, C.clave(fuente='kaggle/test.npz', huella=C.huella(X, t.astype('U10'))))
        return self._oficial

    def datos_archivo(self, desde, hasta):
        """GFS histórico de Open-Meteo para fechas pasadas (YYYY-MM-DD). Se guarda sin caducidad: el pasado no cambia."""
        k = C.clave(fuente='open-meteo/historical-forecast', modelo='gfs_global', variables=G.HOURLY, lats=G.LATS.tolist(),
                    lons=G.LONS.tolist(), sin_ajuste_altitud=self.cfg.sin_ajuste_altitud, desde=desde, hasta=hasta)
        nombre = f'gfs_archivo_{k}'
        def cargar():
            got = self.disco.cargar(nombre)
            if got:
                a, m = got; self.stats['gfs_cache_disco'] += 1
                return self._empaquetar(a['X'], a['t'], 'archivo', FUENTE_ARCHIVO, k, descargado=m['descargado'], parametros=m['parametros'])
            X, t, info = self.cliente.descargar_grilla(start_date=desde, end_date=hasta, sin_ajuste_altitud=self.cfg.sin_ajuste_altitud)
            self.stats['descargas_gfs'] += 1
            d = self._empaquetar(X, t, 'archivo', FUENTE_ARCHIVO, k, descargado=self.reloj(), parametros=dict(desde=desde, hasta=hasta, **info))
            self.disco.guardar(nombre, dict(X=d.X, t=d.t.astype('U10')), dict(descargado=d.descargado, parametros=d.parametros, clave=k))
            return d
        return self.vuelos.hacer(nombre, cargar)

    def _cubre(self, d, inicio, horas):
        try:
            indices(d.t, contexto_completo(d.t), inicio, horas)
            return True
        except ServicioNoDisponible:
            return False

    def _cargar_vivo_disco(self):
        k = self.clave_vivo(); got = self.disco.cargar(f'gfs_vivo_{k}')
        if not got: return None
        a, m = got
        try:
            return self._empaquetar(a['X'], a['t'], 'vivo', FUENTE_VIVO, k, descargado=m['descargado'],
                                    verificado=m.get('verificado', m['descargado']), corrida=m.get('corrida'), parametros=m.get('parametros', {}))
        except ErrorEntrada as e:
            LOG.warning('Caché GFS en disco descartada: %s', e); return None

    def _descargar_vivo(self, previo, ahora, horas):
        """Líder del single-flight: renueva por metadatos si la corrida no cambió; si no, descarga una vez."""
        k = self.clave_vivo()
        corrida = None if self.cliente.enfriamiento_restante() > 0 else self.cliente.corrida()
        if previo is not None and corrida and corrida == previo.corrida and self._cubre(previo, ahora, horas):
            self.stats['renovaciones_sin_descarga'] += 1
            d = replace(previo, verificado=self.reloj(), stale=False, aviso=None)
            self.disco.actualizar_meta(f'gfs_vivo_{k}', dict(verificado=d.verificado))
            return d
        X, t, info = self.cliente.descargar_grilla(self.cfg.past_hours, self.cfg.forecast_hours, sin_ajuste_altitud=self.cfg.sin_ajuste_altitud)
        self.stats['descargas_gfs'] += 1
        now = self.reloj()
        d = self._empaquetar(X, t, 'vivo', FUENTE_VIVO, k, descargado=now, verificado=now, corrida=corrida,
                             parametros=dict(past_hours=self.cfg.past_hours, forecast_hours=self.cfg.forecast_hours, **info))
        self.disco.guardar(f'gfs_vivo_{k}', dict(X=d.X, t=d.t.astype('U10')),
                           dict(descargado=d.descargado, verificado=d.verificado, corrida=corrida, parametros=d.parametros, clave=k))
        return d

    def datos_vivo(self, ahora=None, horas=None, espera_s=20.0):
        """GFS actual para pronosticar [ahora, ahora + horas). Fresco si se verificó hace menos de `refresco_h`.
        Si hace falta refrescar y el proveedor falla, usa la caché anterior SOLO si aún cubre el periodo (stale=True)."""
        horas = horas or self.cfg.horizonte_h
        ahora = ahora or datetime.fromtimestamp(self.reloj(), timezone.utc).replace(minute=0, second=0, microsecond=0)
        with self._lock:
            if self._vivo is None: self._vivo = self._cargar_vivo_disco()
            previo = self._vivo
        usable = previo is not None and self._cubre(previo, ahora, horas)
        fresco = previo is not None and self.reloj() - previo.verificado < self.cfg.refresco_h * 3600
        if usable and fresco:
            self.stats['gfs_cache_fresca'] += 1
            return replace(previo, stale=False, aviso=None)
        # Recién descargado pero no cubre lo pedido: no se repite la descarga en ráfaga (evita 429 en bucle)
        if fresco and not usable and (self.cliente.enfriamiento_restante() > 0 or self.reloj() - previo.descargado < 600):
            raise ServicioNoDisponible('El GFS disponible no cubre las próximas horas completas. Prueba más tarde o el ejemplo histórico.')
        try:
            nuevo = self.vuelos.hacer('gfs-vivo', lambda: self._descargar_vivo(previo, ahora, horas), timeout=espera_s if usable else None)
            with self._lock: self._vivo = nuevo
            self._ultimo_error = None
            if not self._cubre(nuevo, ahora, horas):
                raise ServicioNoDisponible('El GFS disponible no cubre las próximas horas completas. Prueba más tarde o el ejemplo histórico.')
            return nuevo
        except (ProveedorNoDisponible, ProveedorError, TimeoutError, ErrorEntrada) as e:
            self._ultimo_error = dict(momento=iso(self.reloj()), error=str(e), tipo=type(e).__name__)
            if usable:
                self.stats['gfs_cache_vencida_usada'] += 1
                edad_h = (self.reloj() - previo.descargado) / 3600
                lima = datetime.fromtimestamp(previo.descargado, timezone(timedelta(hours=-5)))
                return replace(previo, stale=True,
                               aviso=f'GFS guardado el {lima:%d/%m a las %H:%M} (hora de Perú), hace {edad_h:.1f} h; el proveedor no respondió.')
            raise ServicioNoDisponible('El proveedor meteorológico no responde. Vuelve a intentarlo o abre el ejemplo histórico.') from e

    def valido_hasta(self, d, horas=None):
        """Último instante (epoch) desde el que este GFS aún permite pronosticar `horas` horas completas."""
        horas = horas or self.cfg.horizonte_h
        v = np.where(contexto_completo(d.t))[0]
        if len(v) < horas: return None
        return desde_stamp(d.t[v[-1]]).timestamp() - (horas - 1) * 3600

    # ---- bloques de predicción ---------------------------------------------------------------------------------
    def _recorte(self, d, inicio, horas):
        """Tramo de horas a predecir. Vivo: toda la descarga (se reutiliza durante horas). Histórico/archivo: días
        completos alrededor de la ventana (−2 d / +2 d), así consultas parecidas comparten el mismo bloque."""
        if d.modo == 'vivo' or inicio is None: return slice(0, len(d.t))
        h = horas_absolutas(d.t); s = horas_absolutas([stamp(inicio)])[0]
        a = (s - s % 24) - 48; e = s + horas - 1; b = (e - e % 24) + 48 + 23
        idx = np.where((h >= a) & (h <= b))[0]
        if not len(idx): raise ServicioNoDisponible('Los datos GFS no cubren la fecha pedida.')
        return slice(idx[0], idx[-1] + 1)

    def bloque(self, modo, inicio=None, horas=None, desde=None, hasta=None, espera_s=20.0):
        """Bloque de predicción que cubre [inicio, inicio + horas). Una inferencia por (versión del modelo, contenido GFS)."""
        if modo not in MODOS: raise ValueError(f'Modo desconocido: {modo}')
        horas = horas or self.cfg.horizonte_h
        if modo == 'vivo': d = self.datos_vivo(inicio, horas, espera_s)
        elif modo == 'historico': d = self.datos_oficiales()
        else: d = self.datos_archivo(desde, hasta)
        sl = self._recorte(d, inicio, horas)
        X, t = d.X[sl], d.t[sl]
        version = self.modelo.version
        k = C.clave(modelo=version, gfs=d.clave, contenido=C.huella(X, t.astype('U10')))
        b = self.bloques.get(k)
        if b is None:
            b = self.vuelos.hacer(f'bloque-{k}', lambda: self._calcular(k, d, X, t, version))
        else:
            self.stats['bloque_cache_memoria'] += 1
        return replace(b, stale=d.stale, aviso=d.aviso, descargado=d.descargado, corrida=d.corrida)

    def _calcular(self, k, d, X, t, version):
        got = self.bloques.get(k)
        if got is not None: return got
        nombre = f'pred_{k}'
        disco = self.disco.cargar(nombre)
        if disco:
            a, m = disco
            b = Bloque(d.modo, d.fuente, a['t'].astype(str), a['ia'], a['desv'], a['gfs'], a['valido'], version, d.clave,
                       d.huella, m['generado'], m['inferencia_s'], d.descargado, d.corrida)
            self.stats['bloque_cache_disco'] += 1
        else:
            pred = self.modelo.predecir(X, t)
            self.stats['inferencias'] += 1
            self.stats['horas_inferidas'] += len(t)
            b = Bloque(d.modo, d.fuente, t, pred.media, pred.desv, X, contexto_completo(t), version, d.clave, d.huella,
                       self.reloj(), pred.segundos, d.descargado, d.corrida)
            try:
                self.disco.guardar(nombre, dict(t=t.astype('U10'), ia=b.ia, desv=b.desv, gfs=b.gfs, valido=b.valido),
                                   dict(generado=b.generado, inferencia_s=b.inferencia_s, model_version=version, gfs_clave=d.clave, modo=d.modo))
            except OSError as e:
                LOG.warning('No se pudo guardar la predicción en disco: %s', e)
        self.bloques.put(k, b)
        return b

    def ventana(self, modo, inicio, horas, **kw):
        """(bloque, índices) para [inicio, inicio + horas): lo que consumen rutas, localidades, puntos, grilla y sectores."""
        b = self.bloque(modo, inicio, horas, **kw)
        return b, b.indices(inicio, horas)

    # ---- consultas sin efectos externos (para /api/meteo/status: nunca descargan ni ejecutan el modelo) ----------
    def vivo_guardado(self):
        """GFS vivo en memoria o, tras un reinicio, el guardado en disco. Sin red."""
        with self._lock:
            if self._vivo is None: self._vivo = self._cargar_vivo_disco()
            return self._vivo

    def clave_bloque(self, d):
        """Clave del bloque de predicción que generaría `bloque()` para el GFS vivo completo `d`."""
        return C.clave(modelo=self.modelo.version, gfs=d.clave, contenido=d.huella)

    def bloque_cacheado(self, d):
        """'memoria' | 'disco' | None: dónde está ya calculada la predicción del GFS vivo `d`."""
        k = self.clave_bloque(d)
        if k in self.bloques.claves(): return 'memoria'
        return 'disco' if self.disco.ruta(f'pred_{k}').is_file() else None

    def horas_seguidas(self, d, inicio):
        """Horas consecutivas con contexto completo desde `inicio` (0 si `inicio` no está o no es válida)."""
        s = stamp(inicio); v = contexto_completo(d.t)
        pos = np.where(d.t == s)[0]
        if not len(pos): return 0
        h = horas_absolutas(d.t); n = 0
        for i in range(pos[0], len(d.t)):
            if not v[i] or (i > pos[0] and h[i] - h[i - 1] != 1): break
            n += 1
        return n

    # ---- estado (resumen interno; /api/meteo/status usa weather.api.estado_meteo) ------------------------------
    def estado(self):
        m = self.modelo
        d = self._vivo
        return dict(
            modelo=dict(disponible=all((m.carpeta / x / 'model.pt').is_file() for x in m.miembros()) if hasattr(m, 'carpeta') else None,
                        **m.info()),
            fuente=dict(nombre=FUENTE_VIVO, modelo='gfs_global', resolucion_deg=0.25, ajuste_altitud_open_meteo=not self.cfg.sin_ajuste_altitud,
                        configuracion='por defecto de Open-Meteo (reproduce el GFS oficial del reto)' if not self.cfg.sin_ajuste_altitud else 'elevation=nan, cell_selection=nearest'),
            vivo=None if d is None else dict(descargado=iso(d.descargado), verificado=iso(d.verificado), corrida=d.corrida,
                                             desde=d.t[0], hasta=d.t[-1], valido_hasta=iso(self.valido_hasta(d)),
                                             edad_h=round((self.reloj() - d.descargado) / 3600, 2),
                                             vencido=self.reloj() - d.verificado >= self.cfg.refresco_h * 3600),
            cache=dict(dir=str(self.cfg.cache_dir), bloques_en_memoria=len(self.bloques), refresco_h=self.cfg.refresco_h),
            proveedor=dict(enfriamiento_s=round(self.cliente.enfriamiento_restante(), 1), ultimo_error=self._ultimo_error,
                           stats=dict(self.cliente.stats)),
            historico_disponible=(Path(self.cfg.data_dir) / 'test.npz').is_file(),
            stats=dict(self.stats))


_SERVICIO, _SERVICIO_LOCK = None, threading.Lock()


def servicio():
    """Instancia compartida por todos los consumidores del proceso (Senda, QuemaSegura, /api/meteo/*)."""
    global _SERVICIO
    if _SERVICIO is None:
        with _SERVICIO_LOCK:
            if _SERVICIO is None: _SERVICIO = ServicioMeteo()
    return _SERVICIO
