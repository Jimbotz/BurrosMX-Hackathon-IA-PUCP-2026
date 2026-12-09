"""/api/meteo/grid y /api/meteo/sectores (fase 4): geometría, orientación, coordenadas, paridad con /puntos,
estadísticas con resultados conocidos, cobertura, validación de polígonos, caché, concurrencia, 429 y compatibilidad.

Unitarias con cliente y modelo sintéticos (sin red ni torch). Integración con el R13 real en modo histórico."""
import http.client
import json
import math
import os
import tempfile
import threading
import unittest
from datetime import timedelta
from http.server import ThreadingHTTPServer
from urllib.parse import urlencode

os.environ.setdefault('ANDESGUARD_CACHE_DIR', tempfile.mkdtemp(prefix='andesguard-f4-'))   # caché limpia

import numpy as np  # noqa: E402

from _comun import DATA, HAY_DATOS, ClienteFalso, ModeloFalso, Reloj, Respuesta, SesionFalsa, config_prueba  # noqa: E402
from test_servicio import T0  # noqa: E402
import weather.forecast as F  # noqa: E402
from weather import api as A  # noqa: E402
from weather import spatial as S  # noqa: E402
from weather.forecast import ServicioMeteo  # noqa: E402
from weather.inference import Prediccion, validar_entrada  # noqa: E402
from weather.openmeteo import ClienteOpenMeteo, ProveedorNoDisponible  # noqa: E402

HAY_ESTATICO = (DATA / 'static.npz').is_file()
VARS = ('temperature_c', 'humidity_pct', 'u_mps', 'v_mps', 'wind_speed_mps')
FILAS, COLS = np.meshgrid(np.arange(70), np.arange(35), indexing='ij')


class ModeloGradiente(ModeloFalso):
    """Campo de 3 km conocido: T = fila + columna/100 (°C), RH = 50 + fila/2, U = columna/10 − 1, V = fila/20 − 1
    (fila 0 = sur). Constante en el tiempo. Permite verificar orientación, coordenadas y estadísticas exactas."""
    id = 'gradiente'

    @property
    def version(self): return 'gradiente-0001'

    def predecir(self, X, t):
        X, t = validar_entrada(X, t)
        with self._lock: self.inferencias += 1
        if self.demora:
            import time; time.sleep(self.demora)
        P = np.empty((len(X), 70, 35, 4), np.float32)
        P[..., 0] = 50 + FILAS / 2; P[..., 1] = 273.15 + FILAS + COLS / 100
        P[..., 2] = COLS / 10 - 1; P[..., 3] = FILAS / 20 - 1
        return Prediccion(P, np.zeros_like(P), self.demora)


def esperado(var, i, j):
    t, rh, u, v = i + j / 100, 50 + i / 2, j / 10 - 1, i / 20 - 1
    return dict(temperature_c=t, humidity_pct=rh, u_mps=u, v_mps=v, wind_speed_mps=math.hypot(u, v))[var]


def armar(**kw):
    cfg = config_prueba(**kw); reloj = Reloj(T0)
    cli = ClienteFalso(reloj, cfg); mod = ModeloGradiente()
    return ServicioMeteo(cfg, cliente=cli, modelo=mod, reloj=reloj), cli, mod, reloj


def q(**k): return {a: [str(b)] for a, b in k.items()}


def poligono(o, s, e, n):
    return dict(type='Polygon', coordinates=[[[o, s], [e, s], [e, n], [o, n], [o, s]]])


def celdas(i0, i1, j0, j1, margen=1e-6):
    """Polígono que cubre exactamente las celdas filas i0..i1, columnas j0..j1 (bordes reales, con un margen interior)."""
    from weather.inference import estatico
    st = estatico(); ye, xe = S.bordes(st['wrf_lats']), S.bordes(st['wrf_lons'])
    return poligono(xe[j0] + margen, ye[i0] + margen, xe[j1 + 1] - margen, ye[i1 + 1] - margen)


def error(fn, *a):
    try: fn(*a)
    except A.ErrorSolicitud as e: return e
    raise AssertionError('no se lanzó ErrorSolicitud')


# =============================================================================================================
class TestGeometria(unittest.TestCase):
    LATS, LONS = np.array([0.5, 1.5, 2.5]), np.array([0.5, 1.5, 2.5])           # celdas unitarias 0..3

    def test_bordes_y_area(self):
        np.testing.assert_allclose(S.bordes(self.LATS), [0, 1, 2, 3])
        self.assertEqual(S.area_plana([(0, 0), (2, 0), (2, 1), (0, 1)]), 2.0)
        self.assertEqual(S.area_plana([(0, 0), (0, 1), (2, 1), (2, 0)]), 2.0)           # sentido horario: mismo área
        self.assertEqual(S.area_plana([(0, 0), (1, 0), (0, 1)]), 0.5)

    def test_superposicion_por_celda(self):
        f, c, a = S.superposicion([[(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]], self.LATS, self.LONS)
        self.assertEqual(list(zip(f, c)), [(0, 0), (0, 1), (1, 0), (1, 1)]); np.testing.assert_allclose(a, 0.25)
        # Polígono cóncavo en «L»: área total exacta y celdas correctas
        L = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]
        f, c, a = S.superposicion([L], self.LATS, self.LONS)
        self.assertAlmostEqual(a.sum(), S.area_plana(L)); self.assertEqual(len(f), 5)
        # Parcialmente fuera: solo cuenta la parte dentro de la grilla
        f, c, a = S.superposicion([[(-1, 0), (1, 0), (1, 1), (-1, 1)]], self.LATS, self.LONS)
        self.assertEqual(list(zip(f, c)), [(0, 0)]); self.assertAlmostEqual(a.sum(), 1.0)
        # Con hueco: la celda central queda excluida
        ext = [(0, 0), (3, 0), (3, 3), (0, 3)]; hueco = [(1, 1), (2, 1), (2, 2), (1, 2)]
        f, c, a = S.superposicion([ext, hueco], self.LATS, self.LONS)
        self.assertNotIn((1, 1), list(zip(f, c))); self.assertAlmostEqual(a.sum(), 8.0)
        # Fuera por completo
        self.assertEqual(len(S.superposicion([[(5, 5), (6, 5), (6, 6)]], self.LATS, self.LONS)[0]), 0)
        with self.assertRaises(ValueError): S.superposicion([L], self.LATS[::-1], self.LONS)   # exige fila 0 = sur

    def test_autointerseccion_y_contencion(self):
        self.assertTrue(S.autointerseccion([(0, 0), (2, 2), (2, 0), (0, 1)]))
        self.assertFalse(S.autointerseccion([(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]))
        self.assertFalse(S.autointerseccion([(0, 0), (1, 0), (1, 1), (0, 1)]))
        np.testing.assert_array_equal(S.dentro_de([(0.5, 0.5), (2, 2)], [(0, 0), (1, 0), (1, 1), (0, 1)]), [True, False])

    def test_km2(self):
        self.assertAlmostEqual(float(S.km2(1.0, 0.0)), 111.32 ** 2, places=3)
        self.assertAlmostEqual(float(S.km2(1.0, 60.0)), 111.32 ** 2 / 2, places=3)


class TestEstadisticas(unittest.TestCase):
    """Casos sintéticos con resultado conocido para la agregación de sectores."""
    def vals(self, *celdas):        # celdas: (RH, T °C, U, V)
        return np.array([[[rh, t + 273.15, u, v] for rh, t, u, v in celdas]], np.float32)

    def test_media_ponderada_min_max(self):
        series, res, valido = A._estadisticas(self.vals((40, 0, 0, 0), (80, 4, 0, 0)), np.array([1.0, 3.0]))
        e = series[0]
        self.assertEqual(e['temperature_c'], dict(min=0.0, mean=3.0, max=4.0))                 # (0·1 + 4·3) / 4
        self.assertEqual(e['humidity_pct'], dict(min=40.0, mean=70.0, max=80.0))
        self.assertEqual(res['temperature_c'], dict(min=0.0, mean=3.0, max=4.0)); self.assertEqual(valido, 1.0)

    def test_media_de_velocidades_frente_a_vector_medio(self):
        series, res, _ = A._estadisticas(self.vals((50, 0, 3, 0), (50, 0, -3, 0)), np.array([1.0, 1.0]))
        self.assertEqual(series[0]['wind_speed_mps'], dict(min=3.0, mean=3.0, max=3.0))
        self.assertEqual(series[0]['mean_wind_vector'], dict(u_mps=0.0, v_mps=0.0, speed_mps=0.0))   # vientos opuestos se anulan
        series, _, _ = A._estadisticas(self.vals((50, 0, 3, 4), (50, 0, 0, 0)), np.array([1.0, 1.0]))
        self.assertEqual(series[0]['wind_speed_mps']['mean'], 2.5)                               # (5 + 0) / 2
        self.assertEqual(series[0]['mean_wind_vector'], dict(u_mps=1.5, v_mps=2.0, speed_mps=2.5))

    def test_valores_no_finitos_excluidos(self):
        v = self.vals((50, 10, 1, 0), (50, 20, 1, 0)); v[0, 1, 1] = np.nan
        series, res, valido = A._estadisticas(v, np.array([1.0, 1.0]))
        self.assertEqual(series[0]['temperature_c'], dict(min=10.0, mean=10.0, max=10.0)); self.assertEqual(valido, 0.5)
        v[0, 0, 1] = np.nan
        series, res, valido = A._estadisticas(v, np.array([1.0, 1.0]))
        self.assertIsNone(series[0]['temperature_c']['mean']); self.assertIsNone(res['mean_wind_vector'])
        json.dumps(series, allow_nan=False)


class TestValidacion(unittest.TestCase):
    cfg = config_prueba()

    def det(self, body, cfg=None):
        return error(A.validar_sectores, body, cfg or self.cfg).detalles

    def razones(self, body): return {d.get('reason') for d in self.det(body)}

    def sec(self, coords, id='s', tipo='Polygon'): return dict(id=id, geometry=dict(type=tipo, coordinates=coords))

    def test_grid_parametros(self):
        self.assertEqual(A.validar_grid(q(variable='u_mps'))[:4], ('u_mps', 'ia', 'vivo', None))
        campos = lambda qs: {d['field'] for d in error(A.validar_grid, qs).detalles}
        self.assertEqual(campos({}), {'variable'})
        self.assertEqual(campos(q(variable='presion', source='wrf', mode='demo', time='mañana')), {'variable', 'source', 'mode', 'time'})
        self.assertEqual(campos(q(variable='u_mps', time='2026-12-02T18:30:00Z')), {'time'})
        self.assertEqual(campos({'variable': ['u_mps', 'v_mps']}), {'variable'})
        self.assertEqual(A.validar_grid(q(variable='u_mps', bbox='1'))[4][0]['code'], 'unknown_fields')

    def test_sectores_campos_e_ids(self):
        sq = [[[-77.6, -9.6], [-77.5, -9.6], [-77.5, -9.5], [-77.6, -9.6]]]
        self.assertEqual({d['field'] for d in self.det({'mode': 'vivo'})}, {'sectors'})
        self.assertEqual({d['field'] for d in self.det({'sectors': [{'id': 'a'}]})}, {'sectors[0].geometry'})
        self.assertEqual({d['field'] for d in self.det({'sectors': [{'geometry': {'type': 'Polygon', 'coordinates': sq}}]})}, {'sectors[0].id'})
        d = self.det({'sectors': [self.sec(sq, 'a'), self.sec(sq, 'a')]})
        self.assertIn('duplicado', d[0]['message']); self.assertIn('sectors[0]', d[0]['message'])
        self.assertEqual({x['field'] for x in self.det({'sectors': [self.sec(sq)], 'include_cells': 'si'})}, {'include_cells'})
        r = A.validar_sectores({'sectors': [self.sec(sq)], 'zona': 1}, self.cfg)
        self.assertEqual(r[4][0]['code'], 'unknown_fields'); self.assertEqual(r[3][0]['anillos'][0], [(-77.6, -9.6), (-77.5, -9.6), (-77.5, -9.5)])

    def test_geometrias_invalidas(self):
        self.assertEqual(self.razones({'sectors': [self.sec([0, 0], tipo='Point')]}), {'unsupported_geometry'})
        self.assertEqual(self.razones({'sectors': [self.sec([[[[0, 0]]]], tipo='MultiPolygon')]}), {'unsupported_geometry'})
        self.assertEqual(self.razones({'sectors': [self.sec([])]}), {'invalid_ring'})
        self.assertEqual(self.razones({'sectors': [self.sec([[[0, 0], [1, 0], [0, 0]]])]}), {'invalid_ring'})              # < 4 posiciones
        self.assertEqual(self.razones({'sectors': [self.sec([[[0, 0], [1, 0], [1, 95], [0, 0]]])]}), {'invalid_position'})   # lat > 90
        self.assertEqual(self.razones({'sectors': [self.sec([[[0, 0], ['1', 0], [1, 1], [0, 0]]])]}), {'invalid_position'})
        self.assertEqual(self.razones({'sectors': [self.sec([[[0, 0], [1, 1], [2, 2], [0, 0]]])]}), {'degenerate_polygon'})   # colineal
        self.assertEqual(self.razones({'sectors': [self.sec([[[0, 0], [0, 0], [1, 1], [0, 0]]])]}), {'degenerate_polygon'})   # repetidos
        self.assertEqual(self.razones({'sectors': [self.sec([[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]])]}), {'self_intersection'})   # moño
        ext = [[0, 0], [3, 0], [3, 3], [0, 3], [0, 0]]
        self.assertEqual(self.razones({'sectors': [self.sec([ext, [[4, 4], [5, 4], [5, 5], [4, 4]]])]}), {'hole_outside'})

    def test_anillo_abierto_y_posiciones_3d(self):
        r = A.validar_sectores({'sectors': [self.sec([[[0, 0, 3000], [1, 0, 3000], [1, 1, 3000], [0, 1, 3000]]])]}, self.cfg)
        s = r[3][0]; self.assertEqual(len(s['anillos'][0]), 4); self.assertEqual(s['avisos'][0]['code'], 'ring_not_closed')

    def test_limites(self):
        sq = [[[0, 0], [1, 0], [1, 1], [0, 0]]]
        cfg = config_prueba(max_sectores=2, max_vertices_sector=5, max_vertices_total=8)
        self.assertEqual({d['field'] for d in self.det({'sectors': [self.sec(sq, str(i)) for i in range(3)]}, cfg)}, {'sectors'})
        grande = [[[math.cos(a), math.sin(a)] for a in np.linspace(0, 2 * math.pi, 7)]]
        self.assertEqual({d['reason'] for d in self.det({'sectors': [self.sec(grande)]}, cfg)}, {'too_many_vertices'})
        self.assertEqual({d['reason'] for d in self.det({'sectors': [self.sec(sq, 'a'), self.sec(sq, 'b'), self.sec(sq, 'c')]},
                                                         config_prueba(max_vertices_total=8))}, {'too_many_vertices'})


# =============================================================================================================
@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestGrid(unittest.TestCase):
    def setUp(self):
        self.srv, self.cli, self.mod, self.reloj = armar()
        from weather.inference import estatico
        self.st = estatico()

    def test_cinco_variables_dimensiones_orientacion_y_coordenadas(self):
        for var in VARS:
            g = A.grid_meteo(q(variable=var), self.srv)
            m = g['meta']
            for k in ('source', 'mode', 'variable', 'time', 'resolution_km', 'interpolated', 'stale', 'model_version'): self.assertIn(k, m)
            self.assertEqual((m['source'], m['mode'], m['variable'], m['resolution_km'], m['interpolated'], m['stale']),
                             ('ia', 'vivo', var, 3, False, False))
            self.assertEqual(m['time'], T0.strftime('%Y-%m-%dT%H:00:00Z')); self.assertEqual(m['model_version'], 'gradiente-0001')
            self.assertEqual(m['dimensions'], dict(rows=70, cols=35)); self.assertEqual(m['orientation']['row0'], 'sur')
            self.assertEqual((len(g['latitudes']), len(g['longitudes']), len(g['values']), len(g['values'][0])), (70, 35, 70, 35))
            self.assertTrue(all(b > a for a, b in zip(g['latitudes'], g['latitudes'][1:])))       # fila 0 = sur
            self.assertTrue(all(b > a for a, b in zip(g['longitudes'], g['longitudes'][1:])))     # columna 0 = oeste
            np.testing.assert_allclose(g['latitudes'], self.st['wrf_lats'], atol=5e-5)
            np.testing.assert_allclose(g['longitudes'], self.st['wrf_lons'], atol=5e-5)
            for i, j in ((0, 0), (69, 0), (0, 34), (69, 34), (27, 18)):
                self.assertAlmostEqual(g['values'][i][j], esperado(var, i, j), delta=0.006, msg=f'{var} [{i}][{j}]')
            json.dumps(g, allow_nan=False)
        self.assertEqual(self.mod.inferencias, 1)                                         # una inferencia para las 5 variables

    def test_gfs_nativo_sin_interpolar(self):
        g = A.grid_meteo(q(variable='temperature_c', source='gfs'), self.srv)
        m = g['meta']
        self.assertEqual((m['resolution_km'], m['native_resolution_deg'], m['interpolated'], m['model_version']), (27, 0.25, False, None))
        self.assertEqual(m['dimensions'], dict(rows=17, cols=13)); self.assertEqual(m['orientation']['row0'], 'norte')
        self.assertEqual(g['latitudes'][0], -7.25); self.assertEqual(g['latitudes'][-1], -11.25)
        d = self.srv.datos_vivo(T0, 1); i = list(d.t).index(T0.strftime('%Y%m%d%H'))
        self.assertAlmostEqual(g['values'][16][0], float(d.X[i, 16, 0, 1]) - 273.15, delta=0.011)   # fila 16 = sur
        self.assertEqual(self.mod.inferencias, 0)                                         # el GFS no necesita el modelo

    def test_coincide_con_puntos(self):
        pts = [dict(id=f'p{k}', latitude=la, longitude=lo) for k, (la, lo) in enumerate([(-9.53, -77.53), (-8.45, -77.15), (-10.2, -78.0), (-9.0, -77.6)])]
        r = A.pronostico_puntos(dict(points=pts, forecast_hours=4), self.srv)
        for h in range(4):
            tm = (T0 + timedelta(hours=h)).strftime('%Y-%m-%dT%H:00:00Z')
            for var in VARS:
                g = A.grid_meteo(q(variable=var, time=tm), self.srv)
                for p in r['points']:
                    c = p['cells']['ia']
                    self.assertEqual(g['values'][c['row']][c['col']], p['series'][h]['ia'][var], f'{var} {tm} {p["id"]}')
                    self.assertEqual(g['latitudes'][c['row']], c['latitude']); self.assertEqual(g['longitudes'][c['col']], c['longitude'])
        self.assertEqual(self.mod.inferencias, 1)

    def test_horas_validas_y_avisos(self):
        tm = (T0 + timedelta(hours=200)).strftime('%Y-%m-%dT%H:00:00Z')
        e = error(A.grid_meteo, q(variable='u_mps', time=tm), self.srv)
        self.assertEqual((e.estado, e.codigo), (400, 'time_out_of_range')); self.assertTrue(e.detalles[0]['valid_ranges'])
        g = A.grid_meteo(q(variable='u_mps', time=(T0 - timedelta(hours=3)).strftime('%Y-%m-%dT%H:00:00Z')), self.srv)
        self.assertEqual(g['meta']['lead_hours'], -3); self.assertIn('past_time', [w['code'] for w in g['meta']['warnings']])
        g = A.grid_meteo(q(variable='u_mps', time=(T0 + timedelta(hours=5)).strftime('%Y-%m-%dT%H:00:00Z')), self.srv)
        self.assertEqual(g['meta']['lead_hours'], 5); self.assertEqual(g['meta']['age_hours'], 0.0); self.assertIsNotNone(g['meta']['valid_until'])

    def test_historico(self):
        if not HAY_DATOS: self.skipTest('requiere data/test.npz')
        g = A.grid_meteo(q(variable='humidity_pct', mode='historico'), self.srv)
        self.assertEqual((g['meta']['time'], g['meta']['data_kind'], g['meta']['data_source']),
                         ('2024-07-15T05:00:00Z', 'historico', 'GFS oficial de la competencia'))
        self.assertIsNone(g['meta']['lead_hours']); self.assertEqual(self.cli.stats['descargas'], 0)
        e = error(A.grid_meteo, q(variable='humidity_pct', mode='historico', time='2024-07-31T12:00:00Z'), self.srv)   # hueco oficial
        self.assertEqual(e.codigo, 'time_out_of_range')
        gg = A.grid_meteo(q(variable='humidity_pct', mode='historico', source='gfs', time='2024-07-02T00:00:00Z'), self.srv)
        self.assertEqual(gg['meta']['dimensions'], dict(rows=17, cols=13))                # el GFS crudo no necesita contexto

    def test_cache_almacenada_y_proveedor(self):
        A.grid_meteo(q(variable='u_mps'), self.srv)
        self.reloj.avanzar(3); self.cli.fallos = [ProveedorNoDisponible('HTTP 503', reintentar_en=60.0)]
        g = A.grid_meteo(q(variable='u_mps'), self.srv)
        self.assertTrue(g['meta']['stale']); self.assertEqual(g['meta']['data_kind'], 'pronostico_guardado')
        self.assertIn('stale_data', [w['code'] for w in g['meta']['warnings']])
        srv2, cli2, _, _ = armar(); cli2.fallos = [ProveedorNoDisponible('HTTP 429', reintentar_en=120.0, estado=429)]
        e = error(A.grid_meteo, q(variable='u_mps'), srv2)
        self.assertEqual((e.estado, e.codigo, e.reintentar_en), (503, 'provider_unavailable', 120.0))


# =============================================================================================================
@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestSectores(unittest.TestCase):
    def setUp(self):
        self.srv, self.cli, self.mod, self.reloj = armar()
        from weather.inference import estatico
        self.st = estatico()

    def pedir(self, *sectores, **kw):
        return A.sectores_meteo(dict(mode=kw.pop('mode', 'vivo'), forecast_hours=kw.pop('forecast_hours', 3),
                                     sectors=[dict(id=i, geometry=g) for i, g in sectores], **kw), self.srv)

    def test_estadisticas_conocidas_dentro_del_dominio(self):
        r = self.pedir(('bloque', celdas(10, 11, 5, 6)))
        s = r['sectors'][0]
        self.assertEqual((s['status'], s['coverage']['cell_count'], s['coverage']['coverage_pct']), ('ok', 4, 100.0))
        self.assertEqual(sorted((c['row'], c['col']) for c in s['cells']), [(10, 5), (10, 6), (11, 5), (11, 6)])
        for c in s['cells']:
            self.assertAlmostEqual(c['cell_fraction'], 1.0, places=3)
            self.assertAlmostEqual(c['latitude'], float(self.st['wrf_lats'][c['row']]), places=4)
        e = s['series'][0]
        # T = fila + col/100: min 10.05, max 11.06, media ≈ 10.555 (pesos casi iguales; varían con cos(lat))
        self.assertEqual((e['temperature_c']['min'], e['temperature_c']['max']), (10.05, 11.06))
        self.assertAlmostEqual(e['temperature_c']['mean'], 10.555, delta=0.006)
        self.assertEqual(e['humidity_pct']['min'], 55.0); self.assertEqual(e['humidity_pct']['max'], 55.5)
        self.assertEqual(len(s['series']), 3); self.assertEqual(s['summary']['temperature_c']['max'], 11.06)
        # U medio = 0.55 − 1 = −0.45, V medio = 0.525 − 1 = −0.475
        self.assertAlmostEqual(e['mean_wind_vector']['u_mps'], -0.45, delta=0.006)
        self.assertAlmostEqual(e['mean_wind_vector']['v_mps'], -0.475, delta=0.006)
        self.assertGreaterEqual(e['wind_speed_mps']['mean'], e['mean_wind_vector']['speed_mps'])
        m = r['meta']
        self.assertTrue({'mode', 'source', 'model_version', 'resolution_km', 'generated_at', 'stale'} <= set(m))
        self.assertIn('Intersección geométrica', m['method']['membership']); self.assertIn('rescate', m['disclaimer'])
        json.dumps(r, allow_nan=False)

    def test_ponderacion_por_area(self):
        from weather.inference import estatico
        st = estatico(); ye, xe = S.bordes(st['wrf_lats']), S.bordes(st['wrf_lons'])
        # celda (20, 10) completa + mitad oeste de (20, 11): pesos 2:1 -> T = (20.10·2 + 20.11·1) / 3
        g = poligono(xe[10] + 1e-7, ye[20] + 1e-7, (xe[11] + xe[12]) / 2, ye[21] - 1e-7)
        s = self.pedir(('mitad', g))['sectors'][0]
        self.assertEqual(s['coverage']['cell_count'], 2)
        self.assertEqual(sorted(round(c['cell_fraction'], 2) for c in s['cells']), [0.5, 1.0])
        self.assertAlmostEqual(s['series'][0]['temperature_c']['mean'], (20.10 * 2 + 20.11) / 3, delta=0.006)

    def test_cobertura_parcial_fuera_y_pequeno(self):
        from weather.inference import estatico
        st = estatico(); ye, xe = S.bordes(st['wrf_lats']), S.bordes(st['wrf_lons'])
        ancho = xe[4] - xe[0]
        parcial = poligono(xe[0] - ancho, ye[30], xe[0] + ancho, ye[34])                 # mitad fuera por el oeste
        lima = poligono(-77.1, -12.1, -77.0, -12.0)
        invertido = dict(type='Polygon', coordinates=[[[-9.6, -77.6], [-9.5, -77.6], [-9.5, -77.5], [-9.6, -77.5], [-9.6, -77.6]]])
        mini = poligono(-77.5300, -9.5300, -77.5295, -9.5295)
        r = self.pedir(('parcial', parcial), ('lima', lima), ('invertido', invertido), ('mini', mini))
        p, l, inv, mi = r['sectors']
        self.assertEqual(p['status'], 'partial'); self.assertAlmostEqual(p['coverage']['coverage_pct'], 50.0, delta=0.1)
        self.assertEqual({c['col'] for c in p['cells']}, {0, 1, 2, 3}); self.assertIn('partial_coverage', [w['code'] for w in p['warnings']])
        self.assertEqual((l['status'], l['coverage']['cell_count'], l['summary'], l['cells']), ('outside_domain', 0, None, []))
        self.assertTrue(all(e['temperature_c']['mean'] is None and e['mean_wind_vector'] is None for e in l['series']))
        self.assertEqual(len(l['series']), 3)
        self.assertIn('possible_swapped_coordinates', [w['code'] for w in inv['warnings']])
        self.assertEqual((mi['status'], mi['coverage']['cell_count']), ('ok', 1))
        self.assertIn('sector_smaller_than_cell', [w['code'] for w in mi['warnings']])
        self.assertEqual(self.mod.inferencias, 1); self.assertEqual(r['meta']['sectors'], 4)

    def test_hueco_e_include_cells(self):
        ext = celdas(30, 32, 10, 12)['coordinates'][0]
        hueco = celdas(31, 31, 11, 11, margen=1e-4)['coordinates'][0][::-1]
        s = self.pedir(('anillo', dict(type='Polygon', coordinates=[ext, hueco])))['sectors'][0]
        fr = {(c['row'], c['col']): c['cell_fraction'] for c in s['cells']}
        # el hueco deja un marco de 1e-4° dentro de la celda central: 2·1e-4/0,027 + 2·1e-4/0,0273 ≈ 1,5 % de su área
        self.assertAlmostEqual(fr[(31, 11)], 2e-4 / 0.02697 + 2e-4 / 0.02734, delta=0.001)
        self.assertTrue(all(abs(f - 1) < 1e-3 for k, f in fr.items() if k != (31, 11))); self.assertEqual(len(fr), 9)
        sin = self.pedir(('x', celdas(30, 32, 10, 12)), include_cells=False)['sectors'][0]
        self.assertNotIn('cells', sin); self.assertEqual(sin['coverage']['cell_count'], 9)

    def test_varios_sectores_una_inferencia_y_cache_compartida(self):
        secs = [(f's{k}', celdas(k * 6, k * 6 + 4, 2, 30)) for k in range(10)]
        r = self.pedir(*secs, forecast_hours=72)
        self.assertEqual(r['meta']['cells_used'], 10 * 5 * 29)
        A.pronostico_puntos(dict(points=[dict(id='a', latitude=-9.5, longitude=-77.5)]), self.srv)
        A.grid_meteo(q(variable='temperature_c'), self.srv)
        self.srv.ventana('vivo', T0, 72)                                                  # lo que pide Senda
        self.assertEqual((self.mod.inferencias, self.cli.stats['descargas']), (1, 1))

    def test_historico_y_almacenado(self):
        if HAY_DATOS:
            r = self.pedir(('h', celdas(10, 12, 5, 7)), mode='historico', start_time='2024-07-20T12:00:00Z')
            self.assertEqual((r['meta']['data_kind'], r['meta']['start_time']), ('historico', '2024-07-20T12:00:00Z'))
            self.assertEqual(self.cli.stats['descargas'], 0)
        self.pedir(('v', celdas(10, 12, 5, 7)))
        self.reloj.avanzar(3); self.cli.fallos = [ProveedorNoDisponible('HTTP 429', reintentar_en=60.0, estado=429)]
        r = self.pedir(('v', celdas(10, 12, 5, 7)))
        self.assertTrue(r['meta']['stale']); self.assertEqual(r['meta']['data_kind'], 'pronostico_guardado')

    def test_429_real_sin_cache(self):
        cfg = config_prueba(); reloj = Reloj(T0)
        sesion = SesionFalsa([Respuesta(429, headers={'Retry-After': '600'})])
        srv = ServicioMeteo(cfg, cliente=ClienteOpenMeteo(cfg, session=sesion, reloj=lambda: 0.0, dormir=lambda s: None),
                            modelo=ModeloGradiente(), reloj=reloj)
        body = dict(sectors=[dict(id='a', geometry=celdas(1, 2, 1, 2))])
        e = error(A.sectores_meteo, body, srv)
        self.assertEqual((e.estado, e.codigo), (503, 'provider_unavailable')); self.assertGreaterEqual(e.reintentar_en, 599)
        n = len(sesion.llamadas)
        self.assertEqual(error(A.grid_meteo, q(variable='u_mps'), srv).codigo, 'provider_unavailable')
        self.assertEqual(len(sesion.llamadas), n)                                          # enfriamiento: sin nuevas consultas


# =============================================================================================================
@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestHTTP(unittest.TestCase):
    def setUp(self):
        import senderismo
        self.srv, self.cli, self.mod, _ = armar(max_cuerpo_sectores_bytes=4096)
        previo = F._SERVICIO; F._SERVICIO = self.srv
        self.addCleanup(setattr, F, '_SERVICIO', previo)
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), senderismo.App)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close); self.addCleanup(httpd.shutdown)
        self.puerto = httpd.server_address[1]

    def pedir(self, metodo, ruta, datos=None):
        c = http.client.HTTPConnection('127.0.0.1', self.puerto, timeout=60)
        try:
            c.request(metodo, ruta, body=datos, headers={'Content-Type': 'application/json'} if datos is not None else {})
            r = c.getresponse(); b = r.read(); return r.status, dict(r.getheaders()), b
        finally:
            c.close()

    def test_grid_y_sectores_por_http(self):
        st, h, b = self.pedir('GET', '/api/meteo/grid?' + urlencode(dict(variable='wind_speed_mps', source='ia', mode='vivo',
                                                                          time=T0.strftime('%Y-%m-%dT%H:00:00Z'))))
        self.assertEqual(st, 200); g = json.loads(b); self.assertEqual(g['meta']['variable'], 'wind_speed_mps')
        cuerpo = json.dumps(dict(mode='vivo', forecast_hours=2, sectors=[dict(id='a', geometry=celdas(1, 2, 1, 2))])).encode()
        st, _, b = self.pedir('POST', '/api/meteo/sectores', cuerpo)
        self.assertEqual(st, 200); self.assertEqual(json.loads(b)['sectors'][0]['coverage']['cell_count'], 4)

    def test_errores_http(self):
        self.assertEqual(json.loads(self.pedir('GET', '/api/meteo/grid')[2])['code'], 'invalid_request')
        st, h, _ = self.pedir('POST', '/api/meteo/grid', b'{}'); self.assertEqual((st, h['Allow']), (405, 'GET'))
        st, h, _ = self.pedir('GET', '/api/meteo/sectores'); self.assertEqual((st, h['Allow']), (405, 'POST'))
        self.assertEqual(self.pedir('POST', '/api/meteo/sectores', b'{"sectors": [')[0], 400)
        self.assertEqual(json.loads(self.pedir('POST', '/api/meteo/sectores', b'x' * 5000)[2])['code'], 'body_too_large')
        self.cli.fallos = [ProveedorNoDisponible('HTTP 429', reintentar_en=45.0, estado=429)]
        st, h, b = self.pedir('GET', '/api/meteo/grid?variable=u_mps')
        self.assertEqual((st, h['Retry-After'], json.loads(b)['code']), (503, '45', 'provider_unavailable'))

    def test_simultaneas_una_descarga_y_una_inferencia(self):
        self.cli.demora, self.mod.demora = 0.3, 0.3
        res = []
        def grid(v): res.append(self.pedir('GET', f'/api/meteo/grid?variable={v}')[0])
        def sec(k):
            body = json.dumps(dict(sectors=[dict(id=k, geometry=celdas(k, k + 2, 3, 6))])).encode()
            res.append(self.pedir('POST', '/api/meteo/sectores', body)[0])
        hs = [threading.Thread(target=grid, args=(VARS[k % 5],)) for k in range(8)] + [threading.Thread(target=sec, args=(k,)) for k in range(8)]
        [h.start() for h in hs]; [h.join() for h in hs]
        self.assertEqual(res, [200] * 16); self.assertEqual((self.cli.stats['descargas'], self.mod.inferencias), (1, 1))

    def test_compatibilidad_con_endpoints_existentes(self):
        st, _, b = self.pedir('GET', '/api/meteo/status'); s = json.loads(b)
        self.assertEqual(st, 200); self.assertEqual(s['limits']['max_sectors'], self.srv.cfg.max_sectores)
        cuerpo = json.dumps(dict(points=[dict(id='a', latitude=-9.5, longitude=-77.5)], forecast_hours=2)).encode()
        self.assertEqual(self.pedir('POST', '/api/meteo/puntos', cuerpo)[0], 200)
        self.assertEqual(self.pedir('GET', '/api/pronostico/no-existe')[0], 404)
        self.assertEqual(self.pedir('GET', '/api/pronostico/laguna69?modo=otro')[0], 400)
        self.assertEqual(self.pedir('POST', '/api/pronostico/laguna69', b'{}')[0], 501)
        self.assertEqual(self.pedir('GET', '/index.html')[0], 200)
        self.assertEqual(self.pedir('GET', '/api/meteo/otra')[0], 404)


# =============================================================================================================
@unittest.skipUnless(HAY_DATOS, 'requiere data/static.npz y data/test.npz')
class TestIntegracionR13(unittest.TestCase):
    """R13 real, modo histórico: grid = puntos en la misma celda, sector de una celda = grid y bloque compartido con Senda."""
    def test_grid_puntos_sectores_y_senda_comparten_bloque(self):
        import senderismo
        from _comun import servicio_r13
        srv = servicio_r13()
        senderismo.route_forecast('laguna69', 'historico')                                 # bloque del ejemplo de Senda
        n0 = srv.stats['inferencias']
        tm = '2024-07-15T17:00:00Z'
        pts = [dict(id=k, latitude=la, longitude=lo) for k, (la, lo) in enumerate([(-9.53, -77.53), (-9.05, -77.6), (-8.5, -77.2), (-10.1, -77.9)])]
        r = A.pronostico_puntos(dict(mode='historico', start_time=tm, forecast_hours=1, points=pts), srv)
        grids = {v: A.grid_meteo(q(variable=v, mode='historico', time=tm), srv) for v in VARS}
        for p in r['points']:
            c = p['cells']['ia']
            for v in VARS: self.assertEqual(grids[v]['values'][c['row']][c['col']], p['series'][0]['ia'][v], f'{p["id"]} {v}')
        from weather.inference import estatico
        st = estatico(); ye, xe = S.bordes(st['wrf_lats']), S.bordes(st['wrf_lons'])
        c = r['points'][0]['cells']['ia']; i, j = c['row'], c['col']
        g1 = poligono(xe[j] + 1e-6, ye[i] + 1e-6, xe[j + 1] - 1e-6, ye[i + 1] - 1e-6)
        s = A.sectores_meteo(dict(mode='historico', start_time=tm, forecast_hours=1, sectors=[dict(id='celda', geometry=g1)]), srv)['sectors'][0]
        self.assertEqual(s['coverage']['cell_count'], 1)
        for v in ('temperature_c', 'humidity_pct', 'wind_speed_mps'):
            self.assertAlmostEqual(s['series'][0][v]['mean'], grids[v]['values'][i][j], delta=0.011)
        self.assertEqual(srv.stats['inferencias'], n0)                                       # ninguna inferencia extra
        self.assertEqual(grids['temperature_c']['meta']['model_version'], srv.modelo.version)


if __name__ == '__main__':
    unittest.main()
