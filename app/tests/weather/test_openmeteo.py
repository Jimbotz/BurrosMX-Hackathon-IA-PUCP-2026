"""Cliente Open-Meteo con sesión simulada: 429, Retry-After, backoff con jitter, enfriamiento y concurrencia. Sin red."""
import threading
import unittest

import requests

from _comun import Respuesta, SesionFalsa, config_prueba
from weather.openmeteo import ClienteOpenMeteo, ProveedorError, ProveedorNoDisponible, retry_after


class Dormilon:
    def __init__(self): self.esperas, self.t = [], 0.0
    def __call__(self, s): self.esperas.append(s); self.t += s
    def reloj(self): return self.t


def cliente(guion, azar=0.5, **kw):
    d = Dormilon(); s = SesionFalsa(guion)
    c = ClienteOpenMeteo(config_prueba(**kw), session=s, reloj=d.reloj, dormir=d, azar=lambda: azar)
    return c, s, d


class TestRetryAfter(unittest.TestCase):
    def test_formatos(self):
        self.assertEqual(retry_after('30'), 30.0)
        self.assertIsNone(retry_after(None)); self.assertIsNone(retry_after('pronto'))
        self.assertAlmostEqual(retry_after('Wed, 02 Dec 2026 20:00:30 GMT', ahora=1796241600.0), 30.0, places=3)


class TestCliente(unittest.TestCase):
    def test_respeta_retry_after(self):
        c, s, d = cliente([Respuesta(429, headers={'Retry-After': '7'})])
        js = c._get('u', {'latitude': '-9.0'})
        self.assertEqual(d.esperas, [7.0]); self.assertEqual(len(s.llamadas), 2); self.assertIsInstance(js, list)
        self.assertEqual(c.stats['http_429'], 1); self.assertEqual(c.stats['reintentos'], 1)

    def test_backoff_exponencial_con_jitter(self):
        c, s, d = cliente([Respuesta(429), Respuesta(503), Respuesta(429)], azar=0.0)
        c._get('u', {'latitude': '-9.0'})
        self.assertEqual(d.esperas, [0.5, 1.0, 2.0])               # base 1 s · 2^k · (0.5 + 0)
        c2, _, d2 = cliente([Respuesta(429), Respuesta(429)], azar=1.0)
        c2._get('u', {'latitude': '-9.0'})
        self.assertEqual(d2.esperas, [1.5, 3.0])                   # · (0.5 + 1)

    def test_agota_reintentos_y_enfria(self):
        c, s, d = cliente([Respuesta(429)] * 4)
        with self.assertRaises(ProveedorNoDisponible) as e: c._get('u', {'latitude': '-9.0'})
        self.assertEqual(len(s.llamadas), 4)                        # 1 + 3 reintentos, nunca más
        self.assertGreaterEqual(e.exception.reintentar_en, 120.0)
        # durante el enfriamiento no se vuelve a consultar al proveedor
        with self.assertRaises(ProveedorNoDisponible): c._get('u', {'latitude': '-9.0'})
        self.assertEqual(len(s.llamadas), 4); self.assertEqual(c.stats['rechazadas_por_enfriamiento'], 1)
        d.t += 121                                                   # pasa el enfriamiento
        c._get('u', {'latitude': '-9.0'}); self.assertEqual(len(s.llamadas), 5)

    def test_retry_after_excesivo_no_espera(self):
        c, s, d = cliente([Respuesta(429, headers={'Retry-After': '3600'})])
        with self.assertRaises(ProveedorNoDisponible) as e: c._get('u', {'latitude': '-9.0'})
        self.assertEqual(d.esperas, []); self.assertEqual(len(s.llamadas), 1)
        self.assertGreaterEqual(e.exception.reintentar_en, 3600 - 1)

    def test_errores_no_reintentables_y_red(self):
        c, s, _ = cliente([Respuesta(400)])
        with self.assertRaises(ProveedorError): c._get('u', {'latitude': '-9.0'})
        self.assertEqual(len(s.llamadas), 1)
        c, s, d = cliente([requests.ConnectionError('caída'), Respuesta(200, ValueError('no json'))])
        with self.assertRaises(ProveedorError): c._get('u', {'latitude': '-9.0'})
        self.assertEqual(c.stats['errores_red'], 1); self.assertEqual(len(d.esperas), 1)

    def test_intervalo_minimo_entre_solicitudes(self):
        c, s, d = cliente([], intervalo_min_s=2.0)
        c._get('u', {'latitude': '-9.0'}); c._get('u', {'latitude': '-9.0'})
        self.assertEqual(d.esperas, [2.0])

    def test_descarga_completa_y_concurrencia_1(self):
        s = SesionFalsa(horas_n=6)
        c = ClienteOpenMeteo(config_prueba(), session=s)
        X, t, info = c.descargar_grilla(36, 96)
        self.assertEqual(X.shape, (6, 17, 13, 4)); self.assertEqual(info['solicitudes'], 5)   # 221 puntos en lotes de 50
        self.assertAlmostEqual(float(X[0, 0, 0, 1]), 283.15, places=3)
        self.assertAlmostEqual(float(X[0, 0, 0, 2]), -2.0, places=5)   # viento del este (90°) -> U < 0
        # varios hilos a la vez: el cliente nunca tiene más de una solicitud abierta
        hs = [threading.Thread(target=c.descargar_grilla, args=(36, 96)) for _ in range(4)]
        [h.start() for h in hs]; [h.join() for h in hs]
        self.assertEqual(s.max_activas, 1); self.assertEqual(c.stats['descargas_completas'], 5)

    def test_parametros_por_defecto_reproducen_el_gfs_oficial(self):
        s = SesionFalsa(horas_n=2); c = ClienteOpenMeteo(config_prueba(), session=s)
        c.descargar_grilla(36, 96)
        p = s.llamadas[0][1]
        self.assertEqual(p['models'], 'gfs_global'); self.assertEqual((p['past_hours'], p['forecast_hours']), (36, 96))
        self.assertNotIn('elevation', p); self.assertNotIn('cell_selection', p)     # configuración por defecto de Open-Meteo
        s2 = SesionFalsa(horas_n=2); c2 = ClienteOpenMeteo(config_prueba(sin_ajuste_altitud=True), session=s2)
        c2.descargar_grilla(36, 96)
        p2 = s2.llamadas[0][1]
        self.assertEqual(set(p2['elevation'].split(',')), {'nan'}); self.assertEqual(p2['cell_selection'], 'nearest')

    def test_clave_de_cache_incluye_la_configuracion_de_altitud(self):
        from weather.forecast import ServicioMeteo
        a = ServicioMeteo(config_prueba(), cliente=object(), modelo=object()).clave_vivo()
        b = ServicioMeteo(config_prueba(sin_ajuste_altitud=True), cliente=object(), modelo=object()).clave_vivo()
        self.assertNotEqual(a, b)


if __name__ == '__main__':
    unittest.main()
