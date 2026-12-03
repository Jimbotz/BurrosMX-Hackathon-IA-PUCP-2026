"""Fase 5: mantenimiento de la caché en disco, protección de datos activos, archivos dañados, escrituras simultáneas,
fallos de escritura, reutilización de bloques solapados, compresión HTTP, observabilidad y estabilidad de contratos.

Con cliente y modelo sintéticos (sin red ni torch) salvo donde se indica."""
import gzip
import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from datetime import timedelta, timezone, datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault('ANDESGUARD_CACHE_DIR', tempfile.mkdtemp(prefix='andesguard-f5-'))   # caché limpia

import numpy as np  # noqa: E402

from _comun import HAY_DATOS, ROOT, ClienteFalso, ModeloFalso, Reloj, config_prueba  # noqa: E402
from test_servicio import T0  # noqa: E402
import weather.forecast as F  # noqa: E402
from weather import api as A  # noqa: E402
from weather import cache as C  # noqa: E402
from weather.forecast import ServicioMeteo  # noqa: E402
from weather.openmeteo import ProveedorNoDisponible  # noqa: E402

MB = 2 ** 20
NOMBRES = [f'pred_{i:016x}' for i in range(1, 7)]


def almacen():
    return C.AlmacenDisco(tempfile.mkdtemp(prefix='andesguard-almacen-'))


def llenar(al, nombre, mb=1.0, edad_s=0.0, meta=None):
    """Archivo de ~`mb` MB (bytes aleatorios: no se comprimen) con mtime `edad_s` segundos atrás."""
    datos = np.random.default_rng(len(nombre)).integers(0, 255, int(mb * MB), dtype=np.uint8)
    al.guardar(nombre, dict(x=datos), meta or dict(model_version='v1', modo='historico'))
    t = time.time() - edad_s
    os.utime(al.ruta(nombre), (t, t))
    return al.ruta(nombre)


def mantener(al, max_mb=100, ret_s=7 * 86400, tmp_s=3600, gracia_s=600, protegidos=(), obsoleto=None):
    return al.mantener(int(max_mb * MB), ret_s, tmp_s, gracia_s, protegidos, obsoleto)


def armar(**kw):
    cfg = config_prueba(**kw); reloj = Reloj(T0)
    cli = ClienteFalso(reloj, cfg); mod = ModeloFalso()
    return ServicioMeteo(cfg, cliente=cli, modelo=mod, reloj=reloj), cli, mod, reloj


# =============================================================================================================
class TestPoliticaAlmacen(unittest.TestCase):
    def test_limite_de_tamano_borra_por_ultimo_uso_y_respeta_protegidos(self):
        al = almacen()
        for k, n in enumerate(NOMBRES[:5]): llenar(al, n, 1.0, edad_s=(5 - k) * 100)   # NOMBRES[0] es el más antiguo
        inf = mantener(al, max_mb=3.2, protegidos={NOMBRES[0]})
        quedan = sorted(p.name[:-4] for p in al.carpeta.glob('*.npz'))
        self.assertEqual(quedan, sorted([NOMBRES[0], NOMBRES[3], NOMBRES[4]]))         # se van 1 y 2 (los más antiguos sin proteger)
        self.assertEqual(inf['removed'], {'limite_tamano': 2}); self.assertFalse(inf['over_limit'])
        self.assertLessEqual(inf['bytes_after'], 3.2 * MB)

    def test_leer_actualiza_el_ultimo_uso(self):
        al = almacen()
        for k, n in enumerate(NOMBRES[:3]): llenar(al, n, 1.0, edad_s=(3 - k) * 100)
        self.assertIsNotNone(al.cargar(NOMBRES[0]))                                     # el más antiguo se usa ahora
        mantener(al, max_mb=2.2)
        self.assertTrue(al.ruta(NOMBRES[0]).exists()); self.assertFalse(al.ruta(NOMBRES[1]).exists())

    def test_retencion_y_protegidos_por_encima_del_limite(self):
        al = almacen()
        llenar(al, NOMBRES[0], 0.1, edad_s=8 * 86400); llenar(al, NOMBRES[1], 0.1, edad_s=8 * 86400); llenar(al, NOMBRES[2], 0.1)
        inf = mantener(al, protegidos={NOMBRES[1]})
        self.assertEqual(inf['removed'], {'retencion': 1})
        self.assertFalse(al.ruta(NOMBRES[0]).exists()); self.assertTrue(al.ruta(NOMBRES[1]).exists())
        inf = mantener(al, max_mb=0, protegidos={NOMBRES[1], NOMBRES[2]})                # todo protegido: no borra, avisa
        self.assertEqual(inf['removed'], {}); self.assertTrue(inf['over_limit'])

    def test_obsoletos_con_periodo_de_gracia(self):
        al = almacen()
        llenar(al, NOMBRES[0], 0.1, edad_s=3600); llenar(al, NOMBRES[1], 0.1, edad_s=10)
        inf = mantener(al, obsoleto=lambda n, m: 'version_modelo')
        self.assertEqual(inf['removed'], {'version_modelo': 1})
        self.assertFalse(al.ruta(NOMBRES[0]).exists()); self.assertTrue(al.ruta(NOMBRES[1]).exists())   # recién escrito: gracia

    def test_temporales_abandonados_y_propios(self):
        al = almacen(); al.carpeta.mkdir(parents=True, exist_ok=True)
        viejo, nuevo, ajeno = al.carpeta / '.andesguard-abc123x.tmp', al.carpeta / '.andesguard-def456y.tmp', al.carpeta / 'tmpabcdefgh.tmp'
        for p in (viejo, nuevo, ajeno): p.write_bytes(b'x' * 100)
        t = time.time() - 7200
        os.utime(viejo, (t, t)); os.utime(ajeno, (t, t))
        propio = al.carpeta / '.andesguard-propio1.tmp'; propio.write_bytes(b'y'); os.utime(propio, (t, t))
        al._tmp_propios.add(str(propio))                                                 # escritura en curso de este proceso
        inf = mantener(al)
        self.assertEqual(inf['removed'], {'temporal_abandonado': 2})
        self.assertFalse(viejo.exists()); self.assertFalse(ajeno.exists()); self.assertTrue(nuevo.exists()); self.assertTrue(propio.exists())

    def test_no_toca_archivos_ajenos(self):
        al = almacen(); al.carpeta.mkdir(parents=True, exist_ok=True)
        ajenos = [al.carpeta / n for n in ('static.npz', 'test.npz', 'notas.txt', 'pred_corto.npz', 'model.pt', 'pred_0000000000000001.npz.bak')]
        t = time.time() - 30 * 86400
        for p in ajenos: p.write_bytes(b'z' * 1000); os.utime(p, (t, t))
        llenar(al, NOMBRES[0], 0.1, edad_s=30 * 86400)
        mantener(al, max_mb=0)
        self.assertTrue(all(p.exists() for p in ajenos)); self.assertFalse(al.ruta(NOMBRES[0]).exists())

    def test_archivo_en_uso_no_se_borra(self):
        al = almacen(); llenar(al, NOMBRES[0], 0.5, edad_s=30 * 86400)
        with al.usando(NOMBRES[0]):
            inf = mantener(al, max_mb=0)
            self.assertTrue(al.ruta(NOMBRES[0]).exists()); self.assertEqual(inf['removed'], {})
        mantener(al, max_mb=0); self.assertFalse(al.ruta(NOMBRES[0]).exists())

    def test_lecturas_concurrentes_durante_el_mantenimiento(self):
        al = almacen(); llenar(al, NOMBRES[0], 0.5)
        for n in NOMBRES[1:5]: llenar(al, n, 0.5, edad_s=3600)
        errores, alto = [], threading.Event()

        def leer():
            while not alto.is_set():
                if al.cargar(NOMBRES[0]) is None: errores.append('perdido')
        hs = [threading.Thread(target=leer) for _ in range(4)]
        [h.start() for h in hs]
        for _ in range(20): mantener(al, max_mb=0.6)                                    # NOMBRES[0] es el más reciente
        alto.set(); [h.join() for h in hs]
        self.assertEqual(errores, []); self.assertTrue(al.ruta(NOMBRES[0]).exists())


class TestArchivosDanados(unittest.TestCase):
    def test_cargar_descarta_el_archivo_danado(self):
        al = almacen(); p = llenar(al, NOMBRES[0], 0.01)
        p.write_bytes(p.read_bytes()[:200])                                               # truncado
        self.assertIsNone(al.cargar(NOMBRES[0])); self.assertFalse(p.exists())
        self.assertEqual(al.stats['corruptos_descartados'], 1)

    def test_no_borra_si_otro_lo_reemplazo_por_uno_sano(self):
        al = almacen(); p = llenar(al, NOMBRES[0], 0.01)
        st_viejo = p.stat()
        time.sleep(0.01); llenar(al, NOMBRES[0], 0.02)                                   # reemplazo atómico (otro inodo)
        al._descartar_corrupto(p, st_viejo)
        self.assertTrue(p.exists()); self.assertIsNotNone(al.cargar(NOMBRES[0]))

    def test_mantenimiento_elimina_danados(self):
        al = almacen(); al.carpeta.mkdir(parents=True, exist_ok=True)
        al.ruta(NOMBRES[0]).write_bytes(b'no es un npz')
        inf = mantener(al)
        self.assertEqual(inf['removed'], {'corrupto': 1}); self.assertFalse(al.ruta(NOMBRES[0]).exists())


class TestEscrituras(unittest.TestCase):
    def test_escrituras_simultaneas_del_mismo_archivo(self):
        al = almacen(); valores = list(range(12))
        hs = [threading.Thread(target=al.guardar, args=(NOMBRES[0], dict(x=np.full(50000, v, np.int32)), dict(v=v))) for v in valores]
        [h.start() for h in hs]; [h.join() for h in hs]
        a, m = al.cargar(NOMBRES[0])
        self.assertIn(m['v'], valores); self.assertTrue((a['x'] == m['v']).all())        # completo y coherente
        self.assertEqual(list(al.carpeta.glob('*.tmp')), []); self.assertEqual(al.stats['escrituras'], 12)

    def test_fallo_de_escritura_no_deja_temporales(self):
        base = Path(tempfile.mkdtemp()); archivo = base / 'no_es_carpeta'; archivo.write_text('x')
        al = C.AlmacenDisco(archivo)
        with self.assertRaises(OSError): al.guardar(NOMBRES[0], dict(x=np.zeros(3)), {})
        self.assertEqual(al.stats['errores_escritura'], 1)
        al2 = almacen(); al2.carpeta.mkdir(parents=True, exist_ok=True)

        class Malo:                                                                       # falla a mitad de la serialización
            def __array__(self, *a, **k): raise OSError('disco lleno')
        with self.assertRaises(OSError): al2.guardar(NOMBRES[1], dict(x=Malo()), {})
        self.assertEqual(list(al2.carpeta.iterdir()), [])


# =============================================================================================================
class TestServicioCache(unittest.TestCase):
    def test_invalidacion_por_version_del_modelo(self):
        srv, cli, mod, reloj = armar(cache_gracia_s=0)
        b = srv.bloque('vivo', reloj.ahora(), 24)
        viejo = srv.disco.ruta('pred_' + 'f' * 16)
        srv.disco.guardar('pred_' + 'f' * 16, dict(x=np.zeros(3)), dict(model_version='otro-modelo', modo='historico'))
        t = time.time() - 60; os.utime(viejo, (t, t))
        inf = srv.mantener_cache(forzar=True)
        self.assertEqual(inf['removed'], {'version_modelo': 1}); self.assertFalse(viejo.exists())
        self.assertTrue(srv.disco.ruta(f'pred_{srv.clave_bloque(srv.vivo_guardado())}').exists())
        self.assertEqual(b.model_version, 'falso-0001')

    def test_pronostico_reemplazado_y_vigentes_protegidos(self):
        srv, cli, mod, reloj = armar(cache_gracia_s=0, cache_max_mb=1e-6)
        srv.bloque('vivo', reloj.ahora(), 24)
        primero = f'pred_{srv.clave_bloque(srv.vivo_guardado())}'
        reloj.avanzar(3)                                                                  # GFS vencido: nueva descarga
        srv.bloque('vivo', reloj.ahora(), 24)
        segundo = f'pred_{srv.clave_bloque(srv.vivo_guardado())}'
        self.assertNotEqual(primero, segundo)
        for n in (primero,):
            t = time.time() - 60; os.utime(srv.disco.ruta(n), (t, t))
        srv.bloques = C.LRU(4)                                                            # sin bloques en memoria: solo los vigentes
        inf = srv.mantener_cache(forzar=True)
        self.assertFalse(srv.disco.ruta(primero).exists())
        self.assertTrue(srv.disco.ruta(segundo).exists()); self.assertTrue(srv.disco.ruta(f'gfs_vivo_{srv.clave_vivo()}').exists())
        self.assertTrue(inf['over_limit'])                                                # límite diminuto: quedan solo protegidos
        s = A.estado_meteo(srv)
        self.assertIn('cache_over_limit', [w['code'] for w in s['warnings']])

    def test_proveedor_caido_tras_reinicio_usa_el_gfs_guardado(self):
        srv, cli, mod, reloj = armar(cache_max_mb=1e-6, cache_gracia_s=0)
        srv.bloque('vivo', reloj.ahora(), 24); srv.mantener_cache(forzar=True)            # límite diminuto: GFS vigente protegido
        reloj.avanzar(3)
        nuevo = ServicioMeteo(srv.cfg, cliente=ClienteFalso(reloj, srv.cfg), modelo=ModeloFalso(), reloj=reloj)   # "reinicio"
        nuevo.cliente.fallos = [ProveedorNoDisponible('HTTP 429', reintentar_en=60, estado=429)]
        b = nuevo.bloque('vivo', reloj.ahora(), 24)
        self.assertTrue(b.stale); self.assertIn('proveedor no respondió', b.aviso)
        self.assertEqual(nuevo.errores[-1]['source'], 'proveedor')

    def test_espera_agotada_durante_descarga_no_es_error_del_proveedor(self):
        """Medido en vivo: mientras una solicitud descargaba el GFS nuevo (153 s), las demás dejaban de esperar a los 20 s
        y quedaban registradas como errores del proveedor. Ahora reciben el GFS anterior (stale) sin registrar error."""
        srv, cli, mod, reloj = armar()
        srv.datos_vivo(reloj.ahora(), 24)
        reloj.avanzar(3); cli.demora = 0.6                                                # vencido: descarga lenta
        lider = {}
        h = threading.Thread(target=lambda: lider.update(d=srv.datos_vivo(reloj.ahora(), 24))); h.start()
        time.sleep(0.15)
        d = srv.datos_vivo(reloj.ahora(), 24, espera_s=0.05)
        self.assertTrue(d.stale); self.assertIn('se está descargando', d.aviso)
        h.join()
        self.assertFalse(lider['d'].stale); self.assertEqual(cli.stats['descargas'], 2)
        self.assertEqual([e for e in srv.errores if e['source'] == 'proveedor'], [])
        m = A.estado_meteo(srv)
        self.assertIsNone(m['provider']['last_error'])
        self.assertEqual(m['metrics']['live_gfs_cache']['stale_while_downloading'], 1)
        self.assertEqual(m['metrics']['live_gfs_cache']['stale_served'], 1)

    def test_gfs_guardado_danado_se_descarga_de_nuevo(self):
        srv, cli, mod, reloj = armar()
        srv.bloque('vivo', reloj.ahora(), 24)
        p = srv.disco.ruta(f'gfs_vivo_{srv.clave_vivo()}'); p.write_bytes(b'basura')
        nuevo = ServicioMeteo(srv.cfg, cliente=ClienteFalso(reloj, srv.cfg), modelo=ModeloFalso(), reloj=reloj)
        nuevo.bloque('vivo', reloj.ahora(), 24)
        self.assertEqual(nuevo.cliente.stats['descargas'], 1); self.assertEqual(nuevo.disco.stats['corruptos_descartados'], 1)

    def test_fallo_de_escritura_no_tumba_la_solicitud(self):
        base = Path(tempfile.mkdtemp()); archivo = base / 'archivo'; archivo.write_text('x')
        srv, cli, mod, reloj = armar(cache_dir=archivo)
        r = A.pronostico_puntos(dict(points=[dict(id='a', latitude=-9.5, longitude=-77.5)], forecast_hours=2), srv)
        self.assertEqual(len(r['points'][0]['series']), 2)
        s = A.estado_meteo(srv)
        self.assertGreaterEqual(s['cache']['disk_io']['write_errors'], 2)                 # GFS y predicción
        self.assertIn('cache_escritura', [e['source'] for e in s['recent_errors']])

    def test_carpeta_no_dedicada_desactiva_el_mantenimiento(self):
        srv, *_ = armar(cache_dir=ROOT)
        self.assertIsNone(srv.mantener_cache(forzar=True))
        srv2, *_ = armar(cache_dir=Path.home())
        self.assertIsNone(srv2.mantener_cache(forzar=True))

    def test_intervalo_entre_mantenimientos(self):
        srv, cli, mod, reloj = armar(cache_intervalo_s=600)
        srv.bloque('vivo', reloj.ahora(), 24)                                              # escritura nueva -> mantiene
        n = srv.disco.stats['mantenimientos']
        srv.bloque('vivo', reloj.ahora(), 24); srv.bloque('vivo', reloj.ahora(), 6)
        self.assertEqual(srv.disco.stats['mantenimientos'], n)                            # sin escrituras ni intervalo cumplido
        reloj.t += 601; srv.bloque('vivo', reloj.ahora(), 6)
        self.assertEqual(srv.disco.stats['mantenimientos'], n + 1)


@unittest.skipUnless(HAY_DATOS, 'requiere data/test.npz')
class TestBloquesSolapados(unittest.TestCase):
    def test_ventana_dentro_de_un_bloque_en_memoria_no_infiere(self):
        srv, cli, mod, reloj = armar()
        a = srv.bloque('historico', datetime(2024, 7, 15, 5, tzinfo=timezone.utc), 72)
        b = srv.bloque('historico', datetime(2024, 7, 16, 0, tzinfo=timezone.utc), 24)    # otro recorte, pero cubierto
        self.assertIs(a.ia, b.ia); self.assertEqual(mod.inferencias, 1)
        self.assertEqual(srv.stats['bloque_reutilizado_solapado'], 1)
        srv.bloque('historico', datetime(2024, 7, 25, 0, tzinfo=timezone.utc), 24)        # fuera: nueva inferencia
        self.assertEqual(mod.inferencias, 2)
        g = A.grid_meteo({'variable': ['temperature_c'], 'mode': ['historico'], 'time': ['2024-07-17T20:00:00Z']}, srv)
        self.assertEqual(mod.inferencias, 2); self.assertEqual(g['meta']['time'], '2024-07-17T20:00:00Z')


# =============================================================================================================
class TestCompresion(unittest.TestCase):
    def test_acepta_gzip(self):
        for v, esp in [('gzip', True), ('gzip, deflate, br', True), ('br;q=1.0, gzip;q=0.8', True), ('GZIP', True),
                       ('gzip;q=0', False), ('gzip;q=0.0, *;q=1', False), ('*', True), ('*;q=0', False), ('identity', False),
                       ('deflate', False), ('', False), (None, False), ('x-gzip', True), ('gzip;q=abc', False)]:
            self.assertEqual(A.acepta_gzip(v), esp, v)


class TestHTTPOperacion(unittest.TestCase):
    def setUp(self):
        import senderismo
        self.srv, self.cli, self.mod, self.reloj = armar(gzip_min_bytes=1024)
        previo = F._SERVICIO; F._SERVICIO = self.srv
        self.addCleanup(setattr, F, '_SERVICIO', previo)
        httpd = senderismo.Servidor(('127.0.0.1', 0), senderismo.App)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close); self.addCleanup(httpd.shutdown)
        self.puerto = httpd.server_address[1]

    def pedir(self, metodo, ruta, datos=None, enc=None):
        c = http.client.HTTPConnection('127.0.0.1', self.puerto, timeout=60)
        h = dict(enc or {})
        if datos is not None: h['Content-Type'] = 'application/json'
        try:
            c.request(metodo, ruta, body=datos, headers=h)
            r = c.getresponse(); b = r.read(); return r.status, dict(r.getheaders()), b
        finally:
            c.close()

    def cuerpo(self, n=40, horas=24):
        return json.dumps(dict(points=[dict(id=f'p{i}', latitude=-9.5 + i * 0.01, longitude=-77.5) for i in range(n)],
                               forecast_hours=horas)).encode()

    def test_gzip_respeta_accept_encoding_y_conserva_el_json(self):
        st, h, plano = self.pedir('POST', '/api/meteo/puntos', self.cuerpo())
        self.assertEqual(st, 200); self.assertNotIn('Content-Encoding', h)
        self.assertEqual(h['Vary'], 'Accept-Encoding'); self.assertEqual(int(h['Content-Length']), len(plano))
        st, h, z = self.pedir('POST', '/api/meteo/puntos', self.cuerpo(), {'Accept-Encoding': 'gzip, deflate'})
        self.assertEqual((st, h['Content-Encoding'], h['Vary']), (200, 'gzip', 'Accept-Encoding'))
        self.assertEqual(int(h['Content-Length']), len(z)); self.assertLess(len(z), len(plano) / 3)
        self.assertEqual(json.loads(gzip.decompress(z)), json.loads(plano))               # mismo contenido lógico

    def test_sin_compresion_para_respuestas_pequenas_q0_y_estaticos(self):
        st, h, b = self.pedir('GET', '/api/meteo/otra', enc={'Accept-Encoding': 'gzip'})
        self.assertEqual(st, 404); self.assertNotIn('Content-Encoding', h); self.assertEqual(json.loads(b)['code'], 'not_found')
        st, h, b = self.pedir('POST', '/api/meteo/puntos', self.cuerpo(), {'Accept-Encoding': 'gzip;q=0'})
        self.assertNotIn('Content-Encoding', h); json.loads(b)
        self.assertEqual(int(h['Content-Length']), len(b)); self.assertEqual(h['Vary'], 'Accept-Encoding')
        st, h, b = self.pedir('GET', '/index.html', enc={'Accept-Encoding': 'gzip'})
        self.assertEqual(st, 200); self.assertNotIn('Content-Encoding', h); self.assertNotIn('Vary', h)
        st, h, b = self.pedir('GET', '/api/pronostico/no-existe', enc={'Accept-Encoding': 'gzip'})
        self.assertEqual(st, 404); self.assertNotIn('Content-Encoding', h); self.assertEqual(json.loads(b), {'error': 'Sendero desconocido.'})

    def test_gzip_desactivado(self):
        from dataclasses import replace
        self.srv.cfg = replace(self.srv.cfg, gzip_activo=False)
        st, h, b = self.pedir('POST', '/api/meteo/puntos', self.cuerpo(), {'Accept-Encoding': 'gzip'})
        self.assertNotIn('Content-Encoding', h); self.assertNotIn('Vary', h); json.loads(b)

    def test_cola_de_conexiones_y_rafaga_de_clientes(self):
        import senderismo
        self.assertEqual(senderismo.Servidor.request_queue_size, int(os.environ.get('ANDESGUARD_HTTP_BACKLOG', 128)))
        res, lock = [], threading.Lock()

        def uno():
            t0 = time.perf_counter(); st = self.pedir('GET', '/api/meteo/status')[0]
            with lock: res.append((st, time.perf_counter() - t0))
        hs = [threading.Thread(target=uno) for _ in range(60)]
        [h.start() for h in hs]; [h.join() for h in hs]
        self.assertEqual([r[0] for r in res], [200] * 60)
        self.assertLess(max(r[1] for r in res), 30)

    def test_integracion_cuatro_endpoints_y_metricas(self):
        t = self.reloj.ahora().strftime('%Y-%m-%dT%H:00:00Z')
        self.assertEqual(self.pedir('POST', '/api/meteo/puntos', self.cuerpo(2, 6))[0], 200)
        self.assertEqual(self.pedir('GET', f'/api/meteo/grid?variable=humidity_pct&time={t}')[0], 200)
        sec = json.dumps(dict(forecast_hours=6, sectors=[dict(id='a', geometry=dict(type='Polygon', coordinates=[
            [[-77.6, -9.6], [-77.5, -9.6], [-77.5, -9.5], [-77.6, -9.6]]]))])).encode()
        self.assertEqual(self.pedir('POST', '/api/meteo/sectores', sec)[0], 200)
        st, h, b = self.pedir('GET', '/api/meteo/status', enc={'Accept-Encoding': 'gzip'})
        s = json.loads(gzip.decompress(b) if h.get('Content-Encoding') == 'gzip' else b)
        m = s['metrics']
        self.assertEqual((m['inferences'], m['gfs_downloads'], self.mod.inferencias, self.cli.stats['descargas']), (1, 1, 1, 1))
        self.assertEqual(m['prediction_cache']['misses'], 1); self.assertGreaterEqual(m['prediction_cache']['memory_hits'], 2)
        self.assertEqual(m['live_gfs_cache']['fresh_hits'], 2)


# =============================================================================================================
class TestObservabilidad(unittest.TestCase):
    CLAVES_FASE3 = {'status', 'generated_at', 'model', 'source', 'live', 'cache', 'provider', 'historical', 'limits', 'warnings'}
    CACHE_FASE3 = {'directory', 'files_on_disk', 'size_on_disk_mb', 'prediction_blocks_in_memory', 'live_gfs_saved',
                   'live_prediction', 'refresh_hours'}

    def test_contrato_ampliado_sin_romper_el_anterior(self):
        srv, cli, mod, reloj = armar()
        s = A.estado_meteo(srv)
        self.assertLessEqual(self.CLAVES_FASE3, set(s)); self.assertLessEqual(self.CACHE_FASE3, set(s['cache']))
        self.assertTrue({'metrics', 'recent_errors', 'http'} <= set(s))
        self.assertEqual(s['metrics']['inferences'], 0); self.assertEqual(s['recent_errors'], [])
        self.assertEqual(s['cache']['policy']['max_size_mb'], srv.cfg.cache_max_mb)
        self.assertEqual(s['cache']['policy']['retention_days'], srv.cfg.cache_retencion_dias)
        self.assertEqual(s['live']['available'], False)                                     # status no descarga
        self.assertEqual(cli.stats['descargas'], 0); self.assertEqual(mod.inferencias, 0)

    def test_contadores_y_errores_recientes_sin_rutas_internas(self):
        srv, cli, mod, reloj = armar()
        srv.bloque('vivo', reloj.ahora(), 24); srv.bloque('vivo', reloj.ahora(), 24)
        reloj.avanzar(3)
        cli.fallos = [ProveedorNoDisponible(f'fallo leyendo {ROOT}/data/x y {srv.cfg.cache_dir}/y', reintentar_en=10, estado=503)]
        srv.bloque('vivo', reloj.ahora(), 24)                                               # stale
        s = A.estado_meteo(srv); m = s['metrics']
        self.assertEqual((m['inferences'], m['gfs_downloads']), (1, 1))
        self.assertEqual(m['prediction_cache']['memory_hits'], 2); self.assertEqual(m['live_gfs_cache']['stale_served'], 1)
        self.assertEqual(s['recent_errors'][-1]['source'], 'proveedor')
        texto = json.dumps(s, ensure_ascii=False)
        self.assertNotIn(str(ROOT), texto); self.assertNotIn(str(srv.cfg.cache_dir), texto)
        self.assertIn('<repo>/data/x', s['recent_errors'][-1]['message'])
        self.assertGreaterEqual(s['cache']['maintenance']['runs'], 1)

    def test_modelo_no_disponible_se_registra(self):
        srv, cli, mod, reloj = armar()
        def falla(X, t): raise RuntimeError('pesos ausentes')
        mod.predecir = falla
        with self.assertRaises(A.ErrorSolicitud) as e:
            A.pronostico_puntos(dict(points=[dict(id='a', latitude=-9.5, longitude=-77.5)], forecast_hours=2), srv)
        self.assertEqual(e.exception.estado, 503)
        s = A.estado_meteo(srv)
        self.assertEqual(s['metrics']['failed_inferences'], 1); self.assertEqual(s['recent_errors'][-1]['source'], 'modelo')


if __name__ == '__main__':
    unittest.main()
