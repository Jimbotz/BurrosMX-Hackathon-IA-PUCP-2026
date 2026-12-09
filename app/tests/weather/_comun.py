"""Utilidades de prueba: rutas, GFS sintético, sesión HTTP simulada, cliente y modelo falsos (sin red ni cuota)."""
import os
import sys
import tempfile
import threading
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / 'app'
for p in (str(ROOT), str(APP)):
    if p not in sys.path: sys.path.insert(0, p)

import numpy as np  # noqa: E402

from weather.config import Config  # noqa: E402
from weather.inference import ModeloMeteo, Prediccion, validar_entrada  # noqa: E402

DATA = ROOT / 'data'
HAY_DATOS = (DATA / 'static.npz').is_file() and (DATA / 'test.npz').is_file()
GOLDEN = Path(os.environ.get('ANDESGUARD_GOLDEN_DIR', str(Path.home() / '.andesguard-golden' / 'fase1')))


def servicio_r13():
    """Servicio compartido del proceso con el R13. Las pruebas con datos reales comparan con resultados de referencia
    del R13 (fases 1–6); el activo es INIT53 (214 redes, ~5 min por inferencia), validado aparte (models/validaciones/)."""
    from weather import servicio
    from weather.inference import desde_registro
    srv = servicio()
    if srv._modelo is None or srv._modelo.id != 'r13': srv._modelo = desde_registro(id='r13')
    return srv


def config_prueba(**kw):
    base = dict(cache_dir=Path(tempfile.mkdtemp(prefix='andesguard-test-')), intervalo_min_s=0.0, backoff_base_s=1.0,
                backoff_max_s=8.0, espera_max_s=30.0, enfriamiento_s=120.0, reintentos=3)
    base.update(kw)
    return replace(Config(), **base)


def horas(desde, n):
    return np.array([(desde + timedelta(hours=i)).strftime('%Y%m%d%H') for i in range(n)])


def gfs_sintetico(t, semilla=0):
    rng = np.random.default_rng(semilla); n = len(t)
    X = np.empty((n, 17, 13, 4), np.float32)
    X[..., 0] = 60 + 10 * rng.standard_normal((n, 17, 13)).clip(-3, 3)
    X[..., 1] = 285 + 3 * rng.standard_normal((n, 17, 13))
    X[..., 2:] = 2 * rng.standard_normal((n, 17, 13, 2))
    return X


class Reloj:
    """Reloj controlable (epoch UTC)."""
    def __init__(self, dt): self.t = dt.timestamp()
    def __call__(self): return self.t
    def avanzar(self, horas): self.t += horas * 3600
    def ahora(self): return datetime.fromtimestamp(self.t, timezone.utc).replace(minute=0, second=0, microsecond=0)


class ClienteFalso:
    """Imita ClienteOpenMeteo.descargar_grilla/corrida sin red. `fallos`: excepciones a lanzar en las próximas descargas."""
    def __init__(self, reloj, cfg, demora=0.0, corrida=None):
        self.reloj, self.cfg, self.demora, self._corrida = reloj, cfg, demora, corrida
        self.fallos, self.stats, self.enfriado = [], Counter(), 0.0
        self.lock = threading.Lock()

    def enfriamiento_restante(self): return self.enfriado

    def corrida(self):
        self.stats['corrida'] += 1
        return self._corrida

    def descargar_grilla(self, past_hours=None, forecast_hours=None, start_date=None, end_date=None, sin_ajuste_altitud=True):
        import time
        with self.lock:
            self.stats['descargas'] += 1
            if self.fallos: raise self.fallos.pop(0)
        if self.demora: time.sleep(self.demora)
        ahora = self.reloj.ahora()
        t = horas(ahora - timedelta(hours=past_hours), past_hours + forecast_hours)
        return gfs_sintetico(t, int(self.reloj.t) % 1000), t, dict(solicitudes=5, segundos=self.demora)


class ModeloFalso(ModeloMeteo):
    """Modelo determinista y rápido para probar caché/concurrencia: T de 3 km = media del GFS en t."""
    id = 'falso'

    def __init__(self, demora=0.0):
        self.demora, self.inferencias, self.cargas, self._lock = demora, 0, 0, threading.Lock()

    @property
    def version(self): return 'falso-0001'

    def cargar(self):
        with self._lock: self.cargas += 1

    def predecir(self, X, t):
        import time
        X, t = validar_entrada(X, t)
        with self._lock: self.inferencias += 1
        if self.demora: time.sleep(self.demora)
        P = np.broadcast_to(X.mean(axis=(1, 2))[:, None, None, :], (len(X), 70, 35, 4)).copy()
        return Prediccion(P, np.zeros_like(P), self.demora)

    def info(self):
        return dict(id=self.id, version=self.version, n_familias=1, n_miembros=1, familias={'falso': ['falso']}, cargado=True)


class Respuesta:
    def __init__(self, estado, js=None, headers=None):
        self.status_code, self._js, self.headers = estado, js, headers or {}

    def json(self):
        if isinstance(self._js, Exception): raise self._js
        return self._js


class SesionFalsa:
    """requests.Session simulada: devuelve las respuestas programadas en orden; luego 200 con datos válidos."""
    def __init__(self, guion=None, horas_n=6):
        self.guion, self.llamadas, self.horas_n, self._lock = list(guion or []), [], horas_n, threading.Lock()
        self.activas, self.max_activas = 0, 0

    def get(self, url, params=None, timeout=None):
        import time
        with self._lock:
            self.llamadas.append((url, dict(params or {}))); self.activas += 1
            self.max_activas = max(self.max_activas, self.activas)
            paso = self.guion.pop(0) if self.guion else None
        try:
            time.sleep(0.01)
            if isinstance(paso, Exception): raise paso
            if paso is not None: return paso
            if params is None:     # metadatos
                return Respuesta(200, {'last_run_initialisation_time': 1796212800})
            lats = [float(x) for x in params['latitude'].split(',')]
            t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
            tiempos = [(t0 + timedelta(hours=i)).strftime('%Y-%m-%dT%H:00') for i in range(self.horas_n)]
            punto = dict(hourly=dict(time=tiempos, temperature_2m=[10.0] * self.horas_n, relative_humidity_2m=[70.0] * self.horas_n,
                                     wind_speed_10m=[2.0] * self.horas_n, wind_direction_10m=[90.0] * self.horas_n))
            return Respuesta(200, [punto] * len(lats))
        finally:
            with self._lock: self.activas -= 1
