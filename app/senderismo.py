"""Sirve la app web móvil y el pronóstico BurrosMX para senderos de Áncash."""
import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

import numpy as np
import requests

from gfs_forecast import get_gfs_forecast

APP = Path(__file__).resolve().parent
WEB = APP / 'senderismo_web'
DATA = APP.parent / 'data'
WEIGHTS = APP.parent / 'models' / 'senderismo'
TILES = APP / 'cartografia_senderismo' / 'region.sqlite'
TILE_PATH = re.compile(r'/teselas/(satelite|relieve)/(\d{1,2})/(\d{1,5})/(\d{1,5})\.(webp|png)')
ROUTES = {route['id']: route for route in json.loads((WEB / 'rutas.json').read_text())}
LIMA = timezone(timedelta(hours=-5))
ARCHIVE = datetime(2024, 7, 15, tzinfo=LIMA)
GFS_CACHE = APP / 'gfs_senderismo_cache.npz'
N_HOURS = 72
PAST, FUTURE = 36, 15
SAR_VARIABLES = {'temperature_c', 'humidity_pct', 'wind_speed_mps'}
SAR_MODEL_VERSION = 'BurrosMX R8/R11–R13 (7 redes, 5 familias)'
FORECAST_LOCK = Lock()
LOG = logging.getLogger(__name__)


def stamp(value):
    return value.astimezone(timezone.utc).strftime('%Y%m%d%H')


def utc_hour():
    return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


def feeds(mode, hour):
    if mode == 'historico':
        if not (DATA / 'test.npz').is_file():
            raise FileNotFoundError('Para el ejemplo histórico instala data/test.npz de la competencia.')
        with np.load(DATA / 'test.npz') as archive:
            times = archive['times'].astype(str)
            keep = (times >= stamp(hour - timedelta(hours=PAST))) & (times < stamp(hour + timedelta(hours=N_HOURS + FUTURE)))
            return archive['X'][keep], times[keep], 'GFS oficial de la competencia', None

    source = 'NOAA GFS vía Open-Meteo'
    try:
        options = dict(forecast_hours=96, past_hours=PAST + 1, cache_path=str(GFS_CACHE),
                       retries=1, sin_ajuste_altitud=True)
        x, times = get_gfs_forecast(**options, cache_max_age_h=2)
        limits = (stamp(hour - timedelta(hours=PAST)), stamp(hour + timedelta(hours=N_HOURS + FUTURE - 1)))
        if any(limit not in times for limit in limits):
            x, times = get_gfs_forecast(**options, cache_max_age_h=0)
        return x, times, source, None
    except (requests.RequestException, OSError, RuntimeError, ValueError) as error:
        LOG.warning('No se pudo actualizar el GFS: %s', error)
        if not GFS_CACHE.is_file():
            raise RuntimeError('El proveedor meteorológico no responde. Vuelve a intentarlo o abre el ejemplo histórico.') from error
        with np.load(GFS_CACHE) as cache:
            age = datetime.fromtimestamp(GFS_CACHE.stat().st_mtime, LIMA)
            return cache['X'], cache['times'], source, f'GFS guardado el {age:%d/%m a las %H:%M} (hora de Perú).'


@lru_cache(maxsize=3)
def forecast(mode, hour):
    if not (DATA / 'static.npz').is_file():
        raise FileNotFoundError('Instala data/static.npz de la competencia para ejecutar el modelo.')
    from quema_segura import FAMILIAS, ST, ensamble
    from modelo import grid, interp

    x, times, source, notice = feeds(mode, hour)
    # El contexto cubre las 00 UTC, las ventanas de ±3 h y sus medias móviles de ±12 h.
    wanted = [stamp(hour + timedelta(hours=i)) for i in range(-PAST, N_HOURS + FUTURE)]
    positions = {str(t): i for i, t in enumerate(times)}
    if any(t not in positions for t in wanted):
        raise RuntimeError('El GFS disponible no cubre las próximas 72 horas completas. Prueba más tarde o el ejemplo histórico.')
    aligned = x[[positions[t] for t in wanted]]
    if not np.isfinite(aligned).all():
        raise RuntimeError('El GFS contiene datos incompletos. Prueba más tarde o el ejemplo histórico.')
    pred, _, elapsed = ensamble(aligned, np.array(wanted), pesos=WEIGHTS)
    displayed = slice(PAST, PAST + N_HOURS)
    raw_gfs = aligned[displayed]
    coarse = interp(raw_gfs, grid(ST))
    return pred[displayed], coarse, raw_gfs, ST, {
        'modo': mode, 'fuente': source, 'aviso': notice,
        'inicioUtc': hour.astimezone(timezone.utc).isoformat(timespec='minutes'),
        'horas': [(hour + timedelta(hours=i)).astimezone(LIMA).isoformat(timespec='minutes')
                  for i in range(N_HOURS)],
        'modelos': sum(map(len, FAMILIAS.values())), 'familias': len(FAMILIAS),
        'segundos': round(elapsed, 1),
    }


def route_forecast(route_id, mode):
    with FORECAST_LOCK:
        pred, coarse, _, static, meta = forecast(mode, utc_hour() if mode == 'vivo' else ARCHIVE)
    from riesgo import celda

    profile = ROUTES[route_id]['profile']
    points = [profile[i] for i in np.linspace(0, len(profile) - 1, min(15, len(profile))).round().astype(int)]
    cells = [celda(lat, lon, static['wrf_lats'], static['wrf_lons']) for lon, lat, *_ in points]
    if None in cells:
        raise RuntimeError('Este sendero queda fuera de la cobertura del modelo.')
    i, j = zip(*cells)

    def weather(field):
        samples = field[:, i, j, :].copy()
        samples[..., 1] -= 273.15
        return np.round(samples[..., [1, 0, 2, 3]].astype('float64'), 2).tolist()

    return dict(meta=meta, puntos=points, ia=weather(pred), gfs=weather(coarse))


def grid_query(params, now):
    keys = ('mode', 'source', 'variable', 'time')
    if any(len(params.get(key, ())) != 1 for key in keys):
        raise ValueError('Envía una vez mode, source, variable y time.')
    mode, source, variable, value = (params[key][0] for key in keys)
    if mode not in {'vivo', 'historico'} or source not in {'ia', 'gfs'} or variable not in SAR_VARIABLES:
        raise ValueError('Modo, fuente o variable meteorológica inválida.')
    try:
        requested = datetime.fromisoformat(value)
        if requested.utcoffset() is None:
            raise ValueError()
        requested = requested.astimezone(timezone.utc)
        if requested.minute or requested.second or requested.microsecond:
            raise ValueError()
    except (ValueError, OverflowError):
        raise ValueError('time debe identificar una hora UTC completa en ISO 8601.') from None

    if mode == 'historico':
        start = ARCHIVE
        if not start <= requested < start + timedelta(hours=N_HOURS):
            raise ValueError('La hora está fuera del ejemplo histórico del 15 al 17 de julio de 2024 (Perú).')
    else:
        # Deja terminar una consulta iniciada justo antes del cambio de hora.
        if not now - timedelta(hours=1) <= requested < now + timedelta(hours=N_HOURS):
            raise ValueError('La hora está fuera del pronóstico disponible. Actualiza la selección de horas.')
        start = min(now, requested)
    return mode, source, variable, requested, start


def weather_grid(mode, source, variable, requested, start):
    with FORECAST_LOCK:
        pred, _, raw_gfs, static, forecast_meta = forecast(mode, start)
    index = (requested - start) // timedelta(hours=1)
    is_model = source == 'ia'
    field = (pred if is_model else raw_gfs)[index]
    grid_name = 'wrf' if is_model else 'gfs'
    if variable == 'temperature_c':
        values = field[..., 1].astype(float) - 273.15
    elif variable == 'humidity_pct':
        values = field[..., 0].astype(float)
        values = np.where((values >= 0) & (values <= 100), values, np.nan)
    else:
        values = np.hypot(field[..., 2].astype(float), field[..., 3].astype(float))

    out = {
        'mode': mode, 'source': source, 'variable': variable,
        'time': requested.astimezone(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
        'resolution_km': 3 if is_model else 27,
        'interpolated': False, 'stale': bool(forecast_meta['aviso']),
        'notice': forecast_meta['aviso'], 'gfs_source': forecast_meta['fuente'],
    }
    if is_model:
        out['model_version'] = SAR_MODEL_VERSION
    return {
        'meta': out,
        'latitudes': static[f'{grid_name}_lats'].tolist(),
        'longitudes': static[f'{grid_name}_lons'].tolist(),
        'values': np.where(np.isfinite(values), values.astype(object), None).tolist(),
    }


class App(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path.startswith('/teselas/'):
            self.send_tile(url.path)
            return
        if url.path == '/api/meteo/grid':
            self.send_weather_grid(url.query)
            return
        if not url.path.startswith('/api/'):
            return super().do_GET()
        mode = parse_qs(url.query).get('modo', ['vivo'])[0]
        route_id = url.path.removeprefix('/api/pronostico/')
        if route_id not in ROUTES:
            self.send_json(404, {'error': 'Sendero desconocido.'})
            return
        if mode not in {'vivo', 'historico'}:
            self.send_json(400, {'error': 'Modo de pronóstico desconocido.'})
            return

        try:
            result = route_forecast(route_id, mode)
            self.send_json(200, result)
        except (RuntimeError, FileNotFoundError) as error:
            LOG.warning('Pronóstico %s: %s', route_id, error)
            self.send_json(503, {'error': str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            LOG.exception('Falló la inferencia del sendero %s', route_id)
            self.send_json(503, {'error': 'No se pudo ejecutar el modelo. Vuelve a intentarlo.'})

    def send_weather_grid(self, query):
        try:
            args = grid_query(parse_qs(query, keep_blank_values=True, max_num_fields=16), utc_hour())
        except ValueError as error:
            self.send_json(400, {'error': str(error)})
            return
        try:
            self.send_json(200, weather_grid(*args))
        except (RuntimeError, FileNotFoundError) as error:
            LOG.warning('Meteorología AndesSAR: %s', error)
            self.send_json(503, {'error': str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            LOG.exception('Falló el campo meteorológico de AndesSAR')
            self.send_json(503, {'error': 'No se pudo generar el campo meteorológico.'})

    def send_tile(self, path):
        match = TILE_PATH.fullmatch(path)
        if not match:
            self.send_error(404)
            return
        kind, z, x, y, ext = match.groups()
        if (kind, ext) not in {('satelite', 'webp'), ('relieve', 'png')}:
            self.send_error(404)
            return
        if not TILES.is_file():
            self.send_error(503, 'Region map unavailable')
            return
        with closing(sqlite3.connect(f'{TILES.as_uri()}?mode=ro&immutable=1', uri=True)) as db:
            row = db.execute('SELECT data FROM tiles WHERE kind=? AND z=? AND x=? AND y=?',
                             (kind, int(z), int(x), int(y))).fetchone()
        if not row:
            self.send_error(404)
            return
        data = row[0]
        self.send_response(200)
        self.send_header('Content-Type', f'image/{ext}')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'public, max-age=86400')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, status, result):
        data = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    port = int(os.environ.get('PORT', 8000))
    print(f'Senderismo en http://localhost:{port}', flush=True)
    ThreadingHTTPServer(('0.0.0.0', port), App).serve_forever()
