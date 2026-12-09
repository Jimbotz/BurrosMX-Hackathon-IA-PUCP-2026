"""/api/meteo/status y /api/meteo/puntos (fase 3): contratos, unidades, orientación, cobertura, caché, concurrencia,
errores (proveedor, 429, modelo, caché insuficiente) y compatibilidad con los endpoints existentes.

Las pruebas unitarias usan cliente y modelo falsos (sin red ni torch). Las de integración usan el R13 real y el
test.npz oficial en modo histórico (sin llamadas a Open-Meteo)."""
import http.client
import json
import math
import os
import tempfile
import threading
import unittest
from datetime import timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault('ANDESGUARD_CACHE_DIR', tempfile.mkdtemp(prefix='andesguard-api-'))   # caché limpia

import numpy as np  # noqa: E402

from _comun import DATA, HAY_DATOS, ClienteFalso, ModeloFalso, Reloj, Respuesta, SesionFalsa, config_prueba  # noqa: E402
from test_servicio import T0  # noqa: E402
import weather.forecast as F  # noqa: E402
from weather import api as A  # noqa: E402
from weather.forecast import ServicioMeteo  # noqa: E402
from weather.openmeteo import ClienteOpenMeteo, ProveedorNoDisponible  # noqa: E402

HAY_ESTATICO = (DATA / 'static.npz').is_file()
HUARAZ = dict(id='huaraz', latitude=-9.53, longitude=-77.53)          # dentro de ambos dominios
CHIMBOTE = dict(id='chimbote', latitude=-9.07, longitude=-78.59)      # solo GFS
LIMA = dict(id='lima', latitude=-12.05, longitude=-77.04)             # fuera de ambos
CLAVES_META = {'mode', 'source', 'model_version', 'resolution_km', 'generated_at', 'stale'}
VARIABLES = {'temperature_c', 'humidity_pct', 'u_mps', 'v_mps', 'wind_speed_mps'}


def armar(**kw):
    cfg = config_prueba(**kw); reloj = Reloj(T0)
    cli = ClienteFalso(reloj, cfg); mod = ModeloFalso()
    return ServicioMeteo(cfg, cliente=cli, modelo=mod, reloj=reloj), cli, mod, reloj


def cuerpo(*pts, **kw):
    return dict(mode=kw.pop('mode', 'vivo'), points=list(pts) or [HUARAZ], forecast_hours=kw.pop('forecast_hours', 24), **kw)


def error(fn, *a):
    try: fn(*a)
    except A.ErrorSolicitud as e: return e
    raise AssertionError('no se lanzó ErrorSolicitud')


class TestValidacion(unittest.TestCase):
    cfg = config_prueba()

    def campos(self, body):
        return {d['field'] for d in error(A.validar_puntos, body, self.cfg).detalles}

    def test_cuerpo_valido_y_valores_por_defecto(self):
        modo, horas, inicio, pts, av = A.validar_puntos({'points': [HUARAZ]}, self.cfg)
        self.assertEqual((modo, horas, inicio, av), ('vivo', 24, None, []))
        self.assertEqual(pts, [dict(id='huaraz', latitude=-9.53, longitude=-77.53)])

    def test_campos_obligatorios(self):
        self.assertEqual(self.campos({'mode': 'vivo'}), {'points'})
        self.assertEqual(self.campos({'points': [{'id': 'a'}]}), {'points[0].latitude', 'points[0].longitude'})
        self.assertEqual(self.campos({'points': [{'latitude': -9, 'longitude': -77}]}), {'points[0].id'})
        self.assertEqual(error(A.validar_puntos, [1, 2], self.cfg).codigo, 'invalid_body')

    def test_coordenadas_invalidas(self):
        malos = [{'id': 'a', 'latitude': 91, 'longitude': 0}, {'id': 'b', 'latitude': 0, 'longitude': -181},
                 {'id': 'c', 'latitude': '9', 'longitude': 0}, {'id': 'd', 'latitude': True, 'longitude': 0},
                 {'id': 'e', 'latitude': None, 'longitude': 0}]
        self.assertEqual(self.campos({'points': malos}),
                         {'points[0].latitude', 'points[1].longitude', 'points[2].latitude', 'points[3].latitude', 'points[4].latitude'})

    def test_identificadores(self):
        dup = [dict(HUARAZ), dict(CHIMBOTE, id='huaraz')]
        e = error(A.validar_puntos, {'points': dup}, self.cfg)
        self.assertEqual(e.estado, 400); self.assertIn('duplicado', e.detalles[0]['message'])
        self.assertEqual(self.campos({'points': [dict(HUARAZ, id='')]}), {'points[0].id'})
        self.assertEqual(self.campos({'points': [dict(HUARAZ, id='x' * 65)]}), {'points[0].id'})
        self.assertEqual(A.validar_puntos({'points': [dict(HUARAZ, id=7)]}, self.cfg)[3][0]['id'], 7)   # entero permitido

    def test_horizonte(self):
        for h in (0, 73, -1, 24.0, '24', True):
            self.assertEqual(self.campos({'points': [HUARAZ], 'forecast_hours': h}), {'forecast_hours'}, h)
        self.assertEqual(A.validar_puntos({'points': [HUARAZ], 'forecast_hours': 72}, self.cfg)[1], 72)
        cfg = config_prueba(max_horas_puntos=12)                                   # límite configurable
        self.assertEqual({d['field'] for d in error(A.validar_puntos, {'points': [HUARAZ], 'forecast_hours': 13}, cfg).detalles}, {'forecast_hours'})

    def test_modo_y_start_time(self):
        self.assertEqual(self.campos({'points': [HUARAZ], 'mode': 'archivo'}), {'mode'})
        self.assertEqual(self.campos({'points': [HUARAZ], 'start_time': '2024-07-15T05:00:00Z'}), {'start_time'})   # no en vivo
        for s in ('2024-07-15T05:30:00Z', '2024-07-15T05:00:00', 'ayer', 5):
            self.assertEqual(self.campos({'points': [HUARAZ], 'mode': 'historico', 'start_time': s}), {'start_time'}, s)
        r = A.validar_puntos({'points': [HUARAZ], 'mode': 'historico', 'start_time': '2024-07-15T00:00:00-05:00'}, self.cfg)
        self.assertEqual(r[2].isoformat(), '2024-07-15T05:00:00+00:00')

    def test_limite_de_puntos_y_campos_desconocidos(self):
        cfg = config_prueba(max_puntos=3)
        pts = [dict(HUARAZ, id=str(i)) for i in range(4)]
        self.assertEqual({d['field'] for d in error(A.validar_puntos, {'points': pts}, cfg).detalles}, {'points'})
        self.assertEqual(self.campos({'points': []}), {'points'})
        av = A.validar_puntos({'points': [HUARAZ], 'forecast_hour': 3}, self.cfg)[4]
        self.assertEqual(av[0]['code'], 'unknown_fields')


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestPuntos(unittest.TestCase):
    def setUp(self):
        self.srv, self.cli, self.mod, self.reloj = armar()

    def test_contrato_un_punto(self):
        r = A.pronostico_puntos(cuerpo(HUARAZ), self.srv)
        self.assertEqual(set(r), {'meta', 'points'})
        m = r['meta']
        self.assertTrue(CLAVES_META <= set(m))
        self.assertEqual((m['mode'], m['resolution_km'], m['stale'], m['data_kind']), ('vivo', 3, False, 'pronostico_vivo'))
        self.assertEqual(m['model_version'], 'falso-0001'); self.assertEqual(m['source'], 'NOAA GFS vía Open-Meteo')
        self.assertEqual(m['gfs']['native_resolution_deg'], 0.25); self.assertFalse(m['gfs']['interpolated'])
        p = r['points'][0]
        self.assertEqual((p['id'], p['latitude'], p['longitude']), ('huaraz', -9.53, -77.53))
        self.assertEqual(len(p['series']), 24)
        self.assertEqual(p['series'][0]['time'], T0.strftime('%Y-%m-%dT%H:00:00Z'))         # empieza en la hora UTC actual
        self.assertEqual(p['series'][1]['time'], (T0 + timedelta(hours=1)).strftime('%Y-%m-%dT%H:00:00Z'))
        for e in p['series']:
            self.assertEqual(set(e), {'time', 'ia', 'gfs'}); self.assertEqual(set(e['ia']), VARIABLES); self.assertEqual(set(e['gfs']), VARIABLES)
        json.dumps(r, allow_nan=False)                                                       # sin NaN ni Infinity

    def test_conversion_de_unidades_y_viento(self):
        r = A.pronostico_puntos(cuerpo(HUARAZ, forecast_hours=6), self.srv)
        b, idx = self.srv.ventana('vivo', T0, 6)
        X = b.gfs[idx]; ci = r['points'][0]['cells']['gfs']
        for h, e in enumerate(r['points'][0]['series']):
            # ModeloFalso: el campo de 3 km es la media espacial del GFS -> T(°C) = media(T K) − 273.15
            esperado = X[h].mean(axis=(0, 1))
            self.assertAlmostEqual(e['ia']['temperature_c'], round(float(esperado[1] - 273.15), 2), places=2)
            self.assertAlmostEqual(e['ia']['humidity_pct'], round(float(esperado[0]), 2), places=2)
            g = X[h, ci['row'], ci['col']]                                                   # GFS nativo, sin interpolar
            self.assertAlmostEqual(e['gfs']['temperature_c'], float(g[1]) - 273.15, delta=0.011)
            self.assertEqual((e['gfs']['u_mps'], e['gfs']['v_mps']), (round(float(g[2]), 2), round(float(g[3]), 2)))
            for fuente in ('ia', 'gfs'):
                v = e[fuente]
                self.assertAlmostEqual(v['wind_speed_mps'], math.hypot(v['u_mps'], v['v_mps']), delta=0.011)

    def test_orientacion_de_las_grillas(self):
        norte, sur = dict(id='n', latitude=-8.41, longitude=-77.5), dict(id='s', latitude=-10.26, longitude=-77.5)
        r = A.pronostico_puntos(cuerpo(norte, sur, forecast_hours=1), self.srv)
        cn, cs = r['points'][0]['cells'], r['points'][1]['cells']
        self.assertEqual((cn['ia']['row'], cs['ia']['row']), (69, 0))                      # WRF: fila 0 = sur
        self.assertGreater(cn['gfs']['latitude'], cs['gfs']['latitude'])
        self.assertLess(cn['gfs']['row'], cs['gfs']['row'])                                 # GFS: fila 0 = norte
        self.assertEqual(A.pronostico_puntos(cuerpo(dict(id='x', latitude=-7.25, longitude=-79.0), forecast_hours=1),
                                             self.srv)['points'][0]['cells']['gfs'][('row')], 0)
        b, idx = self.srv.ventana('vivo', T0, 1)
        g = cn['gfs']
        self.assertAlmostEqual(r['points'][0]['series'][0]['gfs']['temperature_c'],
                               round(float(b.gfs[idx][0, g['row'], g['col'], 1]) - 273.15, 2), places=2)
        self.assertLessEqual(cn['ia']['distance_km'], 2.2)                                  # media diagonal de celda de 3 km

    def test_cobertura_del_dominio(self):
        r = A.pronostico_puntos(cuerpo(HUARAZ, CHIMBOTE, LIMA, forecast_hours=2), self.srv)
        h, c, l = r['points']
        self.assertEqual((h['coverage'], c['coverage'], l['coverage']),
                         (dict(ia=True, gfs=True), dict(ia=False, gfs=True), dict(ia=False, gfs=False)))
        self.assertTrue(all(e['ia'] is None and e['gfs'] is not None for e in c['series']))
        self.assertTrue(all(e['ia'] is None and e['gfs'] is None for e in l['series']))
        self.assertEqual([w['code'] for w in c['warnings']], ['outside_model_domain'])
        self.assertEqual([w['code'] for w in l['warnings']], ['outside_model_domain', 'outside_gfs_domain'])
        self.assertIsNone(l['cells']['ia']); self.assertIsNone(l['cells']['gfs'])
        solo_fuera = A.pronostico_puntos(cuerpo(LIMA, forecast_hours=1), self.srv)
        self.assertIn('no_points_in_model_domain', [w['code'] for w in solo_fuera['meta']['warnings']])

    def test_varios_puntos_una_inferencia_y_cache_compartida(self):
        pts = [dict(id=f'p{i}', latitude=-9.0 - i * 0.01, longitude=-77.6) for i in range(50)]
        r = A.pronostico_puntos(cuerpo(*pts, forecast_hours=72), self.srv)
        self.assertEqual(len(r['points']), 50); self.assertEqual(len(r['points'][0]['series']), 72)
        A.pronostico_puntos(cuerpo(HUARAZ, forecast_hours=12), self.srv)
        self.srv.ventana('vivo', T0, 72)                                                    # lo que pide Senda
        self.assertEqual((self.mod.inferencias, self.cli.stats['descargas']), (1, 1))

    def test_modo_historico(self):
        if not HAY_DATOS: self.skipTest('requiere data/test.npz')
        r = A.pronostico_puntos(cuerpo(HUARAZ, mode='historico', forecast_hours=5), self.srv)
        m = r['meta']
        self.assertEqual((m['mode'], m['data_kind'], m['source'], m['start_time']),
                         ('historico', 'historico', 'GFS oficial de la competencia', '2024-07-15T05:00:00Z'))
        self.assertEqual(self.cli.stats['descargas'], 0)                                    # nunca consulta Open-Meteo
        r2 = A.pronostico_puntos(cuerpo(HUARAZ, mode='historico', forecast_hours=3, start_time='2024-07-20T12:00:00Z'), self.srv)
        self.assertEqual(r2['meta']['start_time'], '2024-07-20T12:00:00Z')
        e = error(A.pronostico_puntos, cuerpo(HUARAZ, mode='historico', start_time='2024-07-30T12:00:00Z'), self.srv)  # hueco del 31 jul
        self.assertEqual((e.estado, e.codigo), (400, 'start_time_out_of_range'))
        self.assertTrue(e.detalles[0]['valid_ranges'])

    def test_historico_no_disponible(self):
        srv, *_ = armar(data_dir=Path(tempfile.mkdtemp()))
        e = error(A.pronostico_puntos, cuerpo(HUARAZ, mode='historico'), srv)
        self.assertEqual((e.estado, e.codigo), (503, 'historical_unavailable'))


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestErrores(unittest.TestCase):
    def test_proveedor_caido_sin_cache(self):
        srv, cli, mod, _ = armar()
        cli.fallos = [ProveedorNoDisponible('HTTP 429', reintentar_en=120.0, estado=429)]
        e = error(A.pronostico_puntos, cuerpo(HUARAZ), srv)
        self.assertEqual((e.estado, e.codigo, e.reintentar_en), (503, 'provider_unavailable', 120.0))
        self.assertEqual(mod.inferencias, 0)

    def test_cache_antigua_usada_y_marcada(self):
        srv, cli, mod, reloj = armar()
        A.pronostico_puntos(cuerpo(HUARAZ), srv)
        reloj.avanzar(3)
        cli.fallos = [ProveedorNoDisponible('HTTP 503', reintentar_en=60.0)]
        r = A.pronostico_puntos(cuerpo(HUARAZ), srv)
        m = r['meta']
        self.assertTrue(m['stale']); self.assertEqual(m['data_kind'], 'pronostico_guardado')
        self.assertIn('stale_data', [w['code'] for w in m['warnings']]); self.assertIn('hace 3.0 h', m['notice'])
        self.assertEqual(mod.inferencias, 1)                                                # misma predicción, sin recalcular

    def test_cache_insuficiente(self):
        srv, cli, _, reloj = armar()
        A.pronostico_puntos(cuerpo(HUARAZ), srv)
        reloj.avanzar(80)                                                                   # la caché ya no cubre 24 h
        cli.fallos = [ProveedorNoDisponible('caído', reintentar_en=30.0)]
        self.assertEqual(error(A.pronostico_puntos, cuerpo(HUARAZ), srv).codigo, 'provider_unavailable')
        srv2, *_ = armar(forecast_hours=20)                                                 # descarga corta: no cubre 24 h
        self.assertEqual(error(A.pronostico_puntos, cuerpo(HUARAZ), srv2).codigo, 'forecast_unavailable')

    def test_http_429_real_del_cliente(self):
        cfg = config_prueba(); reloj = Reloj(T0)
        sesion = SesionFalsa([Respuesta(429, headers={'Retry-After': '3600'})])
        srv = ServicioMeteo(cfg, cliente=ClienteOpenMeteo(cfg, session=sesion, reloj=lambda: 0.0, dormir=lambda s: None),
                            modelo=ModeloFalso(), reloj=reloj)
        e = error(A.pronostico_puntos, cuerpo(HUARAZ), srv)
        self.assertEqual((e.estado, e.codigo), (503, 'provider_unavailable')); self.assertGreaterEqual(e.reintentar_en, 3599)
        n = len(sesion.llamadas)
        error(A.pronostico_puntos, cuerpo(HUARAZ), srv)                                     # en enfriamiento: no vuelve a consultar
        self.assertEqual(len(sesion.llamadas), n)
        s = A.estado_meteo(srv)
        self.assertEqual(s['provider']['state'], 'cooldown'); self.assertEqual(s['provider']['http_429'], 1)

    def test_modelo_no_disponible(self):
        class SinPesos(ModeloFalso):
            @property
            def version(self): raise FileNotFoundError('models/senderismo/x/model.pt')
        cfg = config_prueba(); reloj = Reloj(T0)
        srv = ServicioMeteo(cfg, cliente=ClienteFalso(reloj, cfg), modelo=SinPesos(), reloj=reloj)
        e = error(A.pronostico_puntos, cuerpo(HUARAZ), srv)
        self.assertEqual((e.estado, e.codigo), (503, 'model_unavailable'))
        self.assertEqual(A.estado_meteo(srv)['status'], 'unavailable')


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestEstado(unittest.TestCase):
    def test_no_descarga_ni_infiere(self):
        srv, cli, mod, reloj = armar()
        s = A.estado_meteo(srv)
        self.assertEqual((cli.stats['descargas'], cli.stats['corrida'], mod.inferencias), (0, 0, 0))
        self.assertEqual(s['status'], 'degraded'); self.assertFalse(s['live']['available'])
        self.assertIn('no_live_gfs', [w['code'] for w in s['warnings']])
        for k in ('model', 'source', 'live', 'cache', 'provider', 'historical', 'limits', 'warnings', 'generated_at'): self.assertIn(k, s)
        self.assertEqual(s['source']['native_resolution_deg'], 0.25); self.assertEqual(s['limits']['max_points'], srv.cfg.max_puntos)
        json.dumps(s, allow_nan=False)

    def test_refleja_cache_antiguedad_y_validez(self):
        srv, cli, mod, reloj = armar()
        A.pronostico_puntos(cuerpo(HUARAZ), srv)
        s = A.estado_meteo(srv)
        self.assertEqual(s['status'], 'ok'); self.assertEqual(s['cache']['live_prediction'], 'memoria')
        self.assertEqual(s['live']['age_hours'], 0.0); self.assertFalse(s['live']['needs_refresh'])
        self.assertGreaterEqual(s['live']['forecast_hours_available_from_now'], 72); self.assertIsNotNone(s['live']['valid_until'])
        self.assertEqual(s['provider']['state'], 'unknown')                                 # cliente falso sin estadísticas reales
        reloj.avanzar(3)
        s = A.estado_meteo(srv)
        self.assertTrue(s['live']['needs_refresh']); self.assertEqual(s['live']['age_hours'], 3.0)
        self.assertEqual(s['status'], 'degraded'); self.assertIn('stale_gfs', [w['code'] for w in s['warnings']])
        self.assertEqual((cli.stats['descargas'], mod.inferencias), (1, 1))                  # el estado no refrescó nada

    def test_reinicio_lee_el_disco_sin_red(self):
        srv, cli, mod, reloj = armar()
        A.pronostico_puntos(cuerpo(HUARAZ), srv)
        cli2 = ClienteFalso(reloj, srv.cfg)
        srv2 = ServicioMeteo(srv.cfg, cliente=cli2, modelo=ModeloFalso(), reloj=reloj)       # mismo cache_dir
        s = A.estado_meteo(srv2)
        self.assertTrue(s['live']['available']); self.assertEqual(s['cache']['live_prediction'], 'disco')
        self.assertEqual(cli2.stats['descargas'], 0)

    def test_historico_informado(self):
        if not HAY_DATOS: self.skipTest('requiere data/test.npz')
        srv, *_ = armar()
        h = A.estado_meteo(srv)['historical']
        self.assertTrue(h['available']); self.assertEqual(h['default_start'], '2024-07-15T05:00:00Z')
        self.assertEqual(len(h['valid_ranges']), 2)                                          # hueco del 31 jul 2024


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestHTTP(unittest.TestCase):
    """Servidor real de app/senderismo.py con el servicio falso inyectado."""
    def setUp(self):
        import senderismo
        self.srv, self.cli, self.mod, _ = armar()
        previo = F._SERVICIO; F._SERVICIO = self.srv
        self.addCleanup(setattr, F, '_SERVICIO', previo)
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), senderismo.App)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close); self.addCleanup(httpd.shutdown)
        self.puerto = httpd.server_address[1]

    def pedir(self, metodo, ruta, datos=None, encabezados=None):
        c = http.client.HTTPConnection('127.0.0.1', self.puerto, timeout=60)
        try:
            c.request(metodo, ruta, body=datos, headers=encabezados or ({'Content-Type': 'application/json'} if datos is not None else {}))
            r = c.getresponse(); b = r.read()
            return r.status, dict(r.getheaders()), b
        finally:
            c.close()

    def post(self, obj):
        st, h, b = self.pedir('POST', '/api/meteo/puntos', json.dumps(obj).encode())
        return st, h, json.loads(b)

    def test_status_y_puntos(self):
        st, h, b = self.pedir('GET', '/api/meteo/status')
        self.assertEqual(st, 200); self.assertIn('application/json', h['Content-Type']); self.assertIn(json.loads(b)['status'], ('ok', 'degraded'))
        st, _, r = self.post(cuerpo(HUARAZ, CHIMBOTE, forecast_hours=3))
        self.assertEqual(st, 200); self.assertEqual([p['id'] for p in r['points']], ['huaraz', 'chimbote'])

    def test_cabeceras_de_seguridad(self):
        for ruta in ('/api/meteo/status', '/index.html'):
            _, h, _ = self.pedir('GET', ruta)
            self.assertEqual(h['X-Content-Type-Options'], 'nosniff')
            self.assertEqual(h['X-Frame-Options'], 'DENY')
            self.assertIn("frame-ancestors 'none'", h['Content-Security-Policy'])

    def test_errores_http(self):
        st, _, b = self.pedir('POST', '/api/meteo/puntos', b'{"points": [')
        self.assertEqual((st, json.loads(b)['code']), (400, 'invalid_json'))
        st, _, b = self.pedir('POST', '/api/meteo/puntos', b'{"points": [{"id": "a", "latitude": NaN, "longitude": 0}]}')
        self.assertEqual((st, json.loads(b)['code']), (400, 'invalid_json'))                  # NaN no es JSON válido
        st, _, b = self.pedir('POST', '/api/meteo/puntos', b'\xff\xfe')
        self.assertEqual(st, 400)
        st, _, r = self.post({'points': [{'id': 'a'}]})
        self.assertEqual((st, r['code']), (400, 'invalid_request')); self.assertEqual(len(r['details']), 2)
        st, _, b = self.pedir('POST', '/api/meteo/puntos', b'x' * (self.srv.cfg.max_cuerpo_bytes + 1))
        self.assertEqual((st, json.loads(b)['code']), (413, 'body_too_large'))
        st, h, b = self.pedir('GET', '/api/meteo/puntos')
        self.assertEqual((st, h['Allow'], json.loads(b)['code']), (405, 'POST', 'method_not_allowed'))
        self.assertEqual(self.pedir('POST', '/api/meteo/status', b'{}')[0], 405)
        self.assertEqual(json.loads(self.pedir('GET', '/api/meteo/desconocido')[2])['code'], 'not_found')
        self.cli.fallos = [ProveedorNoDisponible('HTTP 429', reintentar_en=90.0, estado=429)]
        st, h, r = self.post(cuerpo(HUARAZ))
        self.assertEqual((st, h['Retry-After'], r['code'], r['retry_after_s']), (503, '90', 'provider_unavailable', 90))

    def test_solicitudes_simultaneas_una_descarga_y_una_inferencia(self):
        self.cli.demora, self.mod.demora = 0.3, 0.3
        res = []
        def una(i):
            st, _, r = self.post(cuerpo(dict(id=f'p{i}', latitude=-9.0 - i * 0.02, longitude=-77.5), forecast_hours=24))
            res.append((st, r['points'][0]['id']))
        hs = [threading.Thread(target=una, args=(i,)) for i in range(16)]
        [h.start() for h in hs]; [h.join() for h in hs]
        self.assertEqual(sorted(res), sorted((200, f'p{i}') for i in range(16)))
        self.assertEqual((self.cli.stats['descargas'], self.mod.inferencias), (1, 1))

    def test_endpoints_existentes_intactos(self):
        self.assertEqual(self.pedir('GET', '/api/pronostico/no-existe')[0], 404)
        self.assertEqual(self.pedir('GET', '/api/pronostico/laguna69?modo=otro')[0], 400)
        self.assertEqual(self.pedir('POST', '/api/pronostico/laguna69', b'{}')[0], 501)     # como antes: POST no soportado
        self.assertEqual(self.pedir('GET', '/index.html')[0], 200)
        self.assertEqual(self.pedir('GET', '/teselas/satelite/99/0/0.png')[0], 404)


@unittest.skipUnless(HAY_DATOS, 'requiere data/static.npz y data/test.npz')
class TestIntegracionR13(unittest.TestCase):
    """R13 real en modo histórico: mismos valores que Senda y bloque compartido (sin inferencias extra)."""
    def test_paridad_con_senda_y_bloque_compartido(self):
        import senderismo
        from riesgo import celda
        from weather import estatico
        from _comun import servicio_r13
        srv = servicio_r13()
        ruta = senderismo.route_forecast('laguna69', 'historico')
        n0 = srv.stats['inferencias']
        lon, lat = ruta['puntos'][0][:2]
        r = A.pronostico_puntos(dict(mode='historico', points=[dict(id='l69', latitude=lat, longitude=lon)], forecast_hours=72), srv)
        self.assertEqual(srv.stats['inferencias'], n0)                                     # reutiliza el bloque de Senda
        st = estatico(); i, j = celda(lat, lon, st['wrf_lats'], st['wrf_lons'])
        p = r['points'][0]; self.assertEqual((p['cells']['ia']['row'], p['cells']['ia']['col']), (i, j))
        for h, e in enumerate(p['series']):
            t, rh, u, v = ruta['ia'][h][0]                                                  # Senda: [T °C, RH, U, V]
            self.assertEqual((e['ia']['temperature_c'], e['ia']['humidity_pct'], e['ia']['u_mps'], e['ia']['v_mps']), (t, rh, u, v))
            self.assertTrue(0 <= e['ia']['humidity_pct'] <= 100)
        self.assertEqual(r['meta']['model_version'], srv.modelo.version)
        self.assertEqual(r['meta']['start_time'], ruta['meta']['inicioUtc'].replace('+00:00', ':00Z'))

    def test_estado_real(self):
        from _comun import servicio_r13
        s = A.estado_meteo(servicio_r13())
        self.assertTrue(s['model']['available']); self.assertEqual(s['model']['members'], 7)
        self.assertTrue(s['model']['model_version'].startswith('r13-')); self.assertTrue(s['historical']['available'])


if __name__ == '__main__':
    unittest.main()
