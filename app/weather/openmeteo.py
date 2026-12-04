"""Cliente de Open-Meteo con control de cuota: una solicitud a la vez, intervalo mínimo entre solicitudes,
reintentos con backoff exponencial y jitter, respeto de Retry-After y enfriamiento tras HTTP 429.

No evade límites: si el proveedor pide esperar más de lo razonable, el cliente deja de consultar durante el
enfriamiento y el servicio usa la caché anterior (identificada como tal) o responde "no disponible".
"""
import logging
import random
import threading
import time
from collections import Counter
from email.utils import parsedate_to_datetime

import requests

import gfs_forecast as G

LOG = logging.getLogger(__name__)
META_MODELOS = ('ncep_gfs025', 'ncep_gfs013')     # metadatos de corrida que publica Open-Meteo para gfs_global
META_URL = 'https://api.open-meteo.com/data/{}/static/meta.json'


class ProveedorNoDisponible(RuntimeError):
    """Open-Meteo no respondió o pidió esperar (429/5xx/red). `reintentar_en` = segundos hasta poder volver a consultar."""
    def __init__(self, mensaje, reintentar_en=0.0, estado=None):
        super().__init__(mensaje); self.reintentar_en = reintentar_en; self.estado = estado


class ProveedorError(RuntimeError):
    """Respuesta inválida del proveedor (4xx distinto de 429, JSON inesperado): no se reintenta."""


def retry_after(valor, ahora=None):
    """Segundos indicados por un encabezado Retry-After (entero o fecha HTTP); None si no hay o no se entiende."""
    if valor is None: return None
    valor = str(valor).strip()
    try: return max(0.0, float(valor))
    except ValueError: pass
    try:
        fecha = parsedate_to_datetime(valor)
        return max(0.0, fecha.timestamp() - (time.time() if ahora is None else ahora))
    except (TypeError, ValueError, IndexError):
        return None


class ClienteOpenMeteo:
    def __init__(self, cfg, session=None, reloj=time.monotonic, dormir=time.sleep, azar=random.random):
        self.cfg, self.session = cfg, session or requests.Session()
        self.reloj, self.dormir, self.azar = reloj, dormir, azar
        self._lock = threading.Lock()                 # concurrencia 1 hacia el proveedor
        self._ultima = None                           # instante (monotónico) de la última solicitud
        self._enfriado_hasta = 0.0
        self.stats = Counter()

    # ---- estado ---------------------------------------------------------------------------------------------
    def enfriamiento_restante(self):
        return max(0.0, self._enfriado_hasta - self.reloj())

    def _enfriar(self, segundos, motivo):
        self._enfriado_hasta = max(self._enfriado_hasta, self.reloj() + segundos)
        self.stats['enfriamientos'] += 1
        LOG.warning('Open-Meteo en enfriamiento %.0f s (%s)', segundos, motivo)

    def _backoff(self, intento):
        base = min(self.cfg.backoff_max_s, self.cfg.backoff_base_s * 2 ** intento)
        return base * (0.5 + self.azar())             # jitter: entre 0.5x y 1.5x

    # ---- solicitudes ----------------------------------------------------------------------------------------
    def _get(self, url, params, reintentos=None):
        reintentos = self.cfg.reintentos if reintentos is None else reintentos
        with self._lock:
            for intento in range(reintentos + 1):
                resta = self.enfriamiento_restante()
                if resta > 0:
                    self.stats['rechazadas_por_enfriamiento'] += 1
                    raise ProveedorNoDisponible(f'Open-Meteo en enfriamiento ({resta:.0f} s restantes).', resta)
                if self._ultima is not None:
                    espera = self.cfg.intervalo_min_s - (self.reloj() - self._ultima)
                    if espera > 0: self.dormir(espera)
                self.stats['solicitudes'] += 1
                estado, demora = None, None
                try:
                    r = self.session.get(url, params=params, timeout=self.cfg.timeout_s)
                    self._ultima = self.reloj()
                    estado = r.status_code
                    if estado == 200:
                        try: return r.json()
                        except ValueError as e: raise ProveedorError(f'Open-Meteo devolvió un JSON inválido: {e}') from e
                    if estado != 429 and estado < 500:
                        raise ProveedorError(f'Open-Meteo respondió HTTP {estado}.')
                    self.stats[f'http_{estado}'] += 1
                    demora = retry_after(r.headers.get('Retry-After'))
                except requests.RequestException as e:
                    self._ultima = self.reloj()
                    self.stats['errores_red'] += 1
                    LOG.warning('Open-Meteo: error de red (%s)', e)
                motivo = f'HTTP {estado}' if estado else 'error de red'
                if demora is None: demora = self._backoff(intento)
                if intento == reintentos or demora > self.cfg.espera_max_s:
                    self._enfriar(max(demora, self.cfg.enfriamiento_s), motivo)
                    raise ProveedorNoDisponible(f'Open-Meteo no disponible ({motivo}).', self.enfriamiento_restante(), estado)
                self.stats['reintentos'] += 1
                LOG.info('Open-Meteo %s: reintento %d en %.1f s', motivo, intento + 1, demora)
                self.dormir(demora)
        raise AssertionError('inalcanzable')

    def descargar_grilla(self, past_hours=None, forecast_hours=None, start_date=None, end_date=None, sin_ajuste_altitud=None):
        """Grilla GFS completa (221 puntos en lotes) -> (X (H,17,13,4), times, info). Una descarga = varias solicitudes."""
        cfg, t0 = self.cfg, time.time()
        if sin_ajuste_altitud is None: sin_ajuste_altitud = cfg.sin_ajuste_altitud
        pts, respuestas, n0 = G.grid_points(), [], self.stats['solicitudes']
        for i in range(0, len(pts), cfg.lote_puntos):
            sub = pts[i:i + cfg.lote_puntos]
            url, params = G.chunk_request([a for a, _ in sub], [b for _, b in sub], past_hours, forecast_hours,
                                          start_date, end_date, sin_ajuste_altitud)
            js = self._get(url, params)
            js = js if isinstance(js, list) else [js]
            if len(js) != len(sub): raise ProveedorError('Open-Meteo devolvió un número distinto de puntos.')
            respuestas += [(a, b, j) for (a, b), j in zip(sub, js)]
        try:
            X, t = G.assemble(respuestas)
        except (KeyError, TypeError, ValueError) as e:
            raise ProveedorError(f'Respuesta de Open-Meteo con formato inesperado: {e}') from e
        self.stats['descargas_completas'] += 1
        return X, t, dict(solicitudes=self.stats['solicitudes'] - n0, segundos=round(time.time() - t0, 2), url=url)

    def corrida(self):
        """Inicialización de la última corrida GFS publicada por Open-Meteo (metadatos, consulta liviana).
        None si no se pudo consultar: el servicio decide entonces por antigüedad."""
        out = {}
        for m in META_MODELOS:
            try:
                js = self._get(META_URL.format(m), None, reintentos=0)
                out[m] = int(js['last_run_initialisation_time'])
            except (ProveedorNoDisponible, ProveedorError, KeyError, TypeError, ValueError) as e:
                LOG.info('Sin metadatos de corrida de %s: %s', m, e)
                return None
        return out
