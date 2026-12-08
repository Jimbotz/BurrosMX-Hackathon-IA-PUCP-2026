"""Sirve la app web móvil y el pronóstico BurrosMX para senderos de Áncash."""
import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

APP = Path(__file__).resolve().parent
WEB = APP / 'senderismo_web'
TILES = APP / 'cartografia_senderismo' / 'region.sqlite'
TILE_PATH = re.compile(r'/teselas/(satelite|relieve)/(\d{1,2})/(\d{1,5})/(\d{1,5})\.(webp|png)')
ROUTES = {route['id']: route for route in json.loads((WEB / 'rutas.json').read_text(encoding='utf-8'))}
LIMA = timezone(timedelta(hours=-5))
ARCHIVE = datetime(2024, 7, 15, tzinfo=LIMA)
N_HOURS = 72
LOG = logging.getLogger(__name__)
# Orígenes que pueden llamar a /api/* desde otro origen: la app Android (Capacitor sirve la web en https://localhost).
# Lista explícita, nunca '*'. La web servida por este mismo servidor no necesita CORS.
CORS_ORIGINS = {o.strip() for o in os.environ.get('ANDESGUARD_CORS_ORIGINS', 'https://localhost,capacitor://localhost').split(',')
                if o.strip()}


def forecast(mode, hour):
    """Ventana de 72 h desde `hour` tomada del servicio compartido (app/weather): una descarga GFS y una
    inferencia se reutilizan entre rutas, perfiles y horas; el servicio maneja caché, concurrencia y errores."""
    from weather import ServicioNoDisponible, estatico, servicio

    srv = servicio()
    try:
        block, idx = srv.ventana(mode, hour, N_HOURS)
    except ServicioNoDisponible as error:
        raise RuntimeError(str(error)) from error
    info = srv.modelo.info()
    return block.ia[idx], block.gfs_3km(idx), estatico(), {
        'modo': mode, 'fuente': block.fuente, 'aviso': block.aviso,
        'inicioUtc': hour.astimezone(timezone.utc).isoformat(timespec='minutes'),
        'horas': [(hour + timedelta(hours=i)).astimezone(LIMA).isoformat(timespec='minutes')
                  for i in range(N_HOURS)],
        'modelos': info['n_miembros'], 'familias': info['n_familias'],
        'modeloId': info['id'], 'modeloVersion': block.model_version,
        'modeloNombre': info.get('nombre', info['id']), 'modeloEstado': info.get('estado'),
        'segundos': round(block.inferencia_s, 1),
    }


def route_forecast(route_id, mode):
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    pred, coarse, static, meta = forecast(mode, now if mode == 'vivo' else ARCHIVE)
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

    # celdas: (fila, columna) de 3 km de cada punto, para saber si dos variantes pasan por el mismo clima del modelo.
    return dict(meta=meta, puntos=points, celdas=[list(cell) for cell in cells], ia=weather(pred), gfs=weather(coarse))


class App(SimpleHTTPRequestHandler):
    # Windows toma el tipo del registro, que a veces dice text/plain para .mjs, y el navegador no carga los módulos.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.webp': 'image/webp'}
    # Cabeceras que no restringen scripts (MapLibre usa workers, Supabase websockets y Google su redirección):
    # sin incrustar la app en otros sitios, sin adivinar tipos y la ubicación solo para la propia app.
    SECURITY_HEADERS = {
        'X-Content-Type-Options': 'nosniff',
        'X-Frame-Options': 'DENY',
        'Content-Security-Policy': "frame-ancestors 'none'; base-uri 'self'; object-src 'none'",
        'Referrer-Policy': 'strict-origin-when-cross-origin',
        'Permissions-Policy': 'geolocation=(self), camera=(), microphone=()',
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path.startswith('/teselas/'):
            self.send_tile(url.path)
            return
        if not url.path.startswith('/api/'):
            return super().do_GET()
        if url.path.startswith('/api/meteo/'):
            from weather.api import atender
            return atender(self, 'GET', url)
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

    def end_headers(self):
        # Los archivos de la app no llevan versión en el nombre: sin esto el navegador los guarda por heurística
        # (horas) y mezcla módulos viejos con nuevos. no-cache revalida con Last-Modified y responde 304 si no cambió.
        if not self.path.startswith(('/api/', '/teselas/')):
            self.send_header('Cache-Control', 'no-cache')
        if self.path.startswith('/api/') and self.headers.get('Origin') in CORS_ORIGINS:
            self.send_header('Access-Control-Allow-Origin', self.headers['Origin'])
            self.send_header('Vary', 'Origin')
        for name, value in self.SECURITY_HEADERS.items():
            self.send_header(name, value)
        super().end_headers()

    def do_OPTIONS(self):
        # Preflight de los POST JSON (/api/meteo/puntos, /api/meteo/sectores) desde la app Android.
        if not self.path.startswith('/api/') or self.headers.get('Origin') not in CORS_ORIGINS:
            self.send_error(403)
            return
        self.send_response(204)
        self.send_header('Access-Control-Allow-Methods', 'GET, POST')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Access-Control-Max-Age', '600')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_POST(self):
        url = urlparse(self.path)
        if url.path.startswith('/api/meteo/'):
            from weather.api import atender
            return atender(self, 'POST', url)
        self.send_error(501, 'Unsupported method')       # mismo comportamiento que antes para el resto de rutas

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
        # Mismo JSON y encabezados que antes; se añade GZIP opcional (Accept-Encoding) igual que en /api/meteo/*
        from weather.api import responder
        responder(self, status, result)


class Servidor(ThreadingHTTPServer):
    """ThreadingHTTPServer con una cola de conexiones mayor. La de socketserver es 5: con ráfagas de clientes el kernel
    descarta conexiones y estas se reintentan tras 1, 3, 7… s (medido: p99 de 1,3–28 s con 25–100 clientes locales).
    Ver docs/WEATHER_BENCHMARKS.md."""
    request_queue_size = int(os.environ.get('ANDESGUARD_HTTP_BACKLOG', 128))
    daemon_threads = True


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    port = int(os.environ.get('PORT', 8000))
    print(f'Senderismo en http://localhost:{port}', flush=True)
    Servidor(('0.0.0.0', port), App).serve_forever()
