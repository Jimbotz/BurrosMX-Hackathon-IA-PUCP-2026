"""Servicio con cliente y modelo falsos: reutilización, single-flight, refresco, 429 con/sin caché, reinicio y validaciones."""
import threading
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from _comun import HAY_DATOS, ClienteFalso, ModeloFalso, Reloj, Respuesta, SesionFalsa, config_prueba, gfs_sintetico, horas
from weather.forecast import ServicioMeteo, ServicioNoDisponible
from weather.inference import ErrorEntrada, contexto_completo, validar_entrada
from weather.openmeteo import ClienteOpenMeteo, ProveedorNoDisponible

T0 = datetime(2026, 12, 2, 18, tzinfo=timezone.utc)


def armar(demora_descarga=0.0, demora_modelo=0.0, corrida=None, **kw):
    cfg = config_prueba(**kw); reloj = Reloj(T0)
    cli = ClienteFalso(reloj, cfg, demora_descarga, corrida); mod = ModeloFalso(demora_modelo)
    return ServicioMeteo(cfg, cliente=cli, modelo=mod, reloj=reloj), cli, mod, reloj


class TestContexto(unittest.TestCase):
    def test_mascara_de_contexto(self):
        t = horas(datetime(2024, 7, 14, 0, tzinfo=timezone.utc), 96)
        m = contexto_completo(t)
        # el 14 jul no tiene sus 00 UTC − 12 h; desde el 15 jul 00 UTC sí. Al final faltan las 15 h futuras.
        self.assertFalse(m[:24].any()); self.assertTrue(m[24:81].all()); self.assertFalse(m[81:].any())
        t2 = np.delete(t, 50)                                        # hueco en la hora 50: invalida 35–71
        m2 = contexto_completo(t2)
        self.assertTrue(m2[34]); self.assertFalse(m2[35:71].any()); self.assertTrue(m2[71])

    def test_validaciones_de_entrada(self):
        t = horas(T0, 3); X = gfs_sintetico(t)
        validar_entrada(X, t)
        with self.assertRaises(ErrorEntrada): validar_entrada(X[:, :, :12], t)                 # forma
        Xc = X.copy(); Xc[..., 1] -= 273.15
        with self.assertRaisesRegex(ErrorEntrada, '°C'): validar_entrada(Xc, t)                 # unidades
        Xn = X.copy(); Xn[0, 0, 0, 0] = np.nan
        with self.assertRaises(ErrorEntrada): validar_entrada(Xn, t)
        with self.assertRaises(ErrorEntrada): validar_entrada(X, t[::-1])                       # orden temporal
        with self.assertRaises(ErrorEntrada): validar_entrada(X, ['2024-07-15'] * 3)


class TestServicioVivo(unittest.TestCase):
    def test_concurrencia_una_descarga_y_una_inferencia(self):
        srv, cli, mod, reloj = armar(demora_descarga=0.3, demora_modelo=0.3)
        barrera, res, errores = threading.Barrier(16), [], []
        def pedir(i):
            barrera.wait()
            try:
                b, idx = srv.ventana('vivo', reloj.ahora() + timedelta(hours=i % 4), 72 - (i % 4))
                res.append(b.model_version)
            except Exception as e: errores.append(e)
        hs = [threading.Thread(target=pedir, args=(i,)) for i in range(16)]
        [h.start() for h in hs]; [h.join() for h in hs]
        self.assertEqual(errores, []); self.assertEqual(len(res), 16)
        self.assertEqual(cli.stats['descargas'], 1); self.assertEqual(mod.inferencias, 1)

    def test_reutiliza_hasta_el_refresco_y_renueva_sin_descargar_si_la_corrida_no_cambia(self):
        srv, cli, mod, reloj = armar(corrida={'ncep_gfs025': 1})
        srv.ventana('vivo', reloj.ahora(), 72)
        reloj.avanzar(1.5); srv.ventana('vivo', reloj.ahora(), 72)
        self.assertEqual((cli.stats['descargas'], mod.inferencias), (1, 1))
        reloj.avanzar(1.0)                                            # 2.5 h: toca verificar; la corrida es la misma
        b, _ = srv.ventana('vivo', reloj.ahora(), 72)
        self.assertEqual(cli.stats['descargas'], 1); self.assertEqual(srv.stats['renovaciones_sin_descarga'], 1)
        self.assertFalse(b.stale); self.assertEqual(mod.inferencias, 1)
        cli._corrida = {'ncep_gfs025': 2}; reloj.avanzar(2.5)        # corrida nueva -> descarga e inferencia nuevas
        srv.ventana('vivo', reloj.ahora(), 72)
        self.assertEqual((cli.stats['descargas'], mod.inferencias), (2, 2))

    def test_gfs_nuevo_sirve_el_pronostico_anterior_mientras_calcula(self):
        srv, cli, mod, reloj = armar(corrida={'ncep_gfs025': 1}); srv.espera_bloque_s = 0.05
        b1, _ = srv.ventana('vivo', reloj.ahora(), 72)
        cli._corrida = {'ncep_gfs025': 2}; reloj.avanzar(2.5); mod.demora = 0.5
        b2, idx = srv.ventana('vivo', reloj.ahora(), 72)               # no espera la inferencia: sirve el anterior
        self.assertTrue(b2.stale); self.assertIn('aún se está calculando', b2.aviso); self.assertEqual(len(idx), 72)
        self.assertEqual((b2.descargado, b2.generado), (b1.descargado, b1.generado))
        srv.ventana('vivo', reloj.ahora(), 72)                         # mientras calcula: otra vez el anterior, sin duplicar
        mod.demora = 0; srv.espera_bloque_s = 5
        b3, _ = srv.ventana('vivo', reloj.ahora(), 72)                 # termina: el nuevo
        self.assertFalse(b3.stale); self.assertNotEqual(b3.descargado, b1.descargado)
        self.assertEqual((cli.stats['descargas'], mod.inferencias, srv.stats['bloque_anterior_servido']), (2, 2, 2))
        reloj.avanzar(80)                                              # el anterior ya no cubre: sin respaldo
        self.assertIsNone(srv._vivo_previo(b3.model_version, reloj.ahora(), 72))

    def test_429_con_cache_usable_devuelve_stale_identificado(self):
        srv, cli, mod, reloj = armar()
        srv.ventana('vivo', reloj.ahora(), 72)
        reloj.avanzar(3)
        cli.fallos.append(ProveedorNoDisponible('HTTP 429', 300, 429))
        b, idx = srv.ventana('vivo', reloj.ahora(), 72)
        self.assertTrue(b.stale); self.assertIn('hace 3.0 h', b.aviso); self.assertEqual(len(idx), 72)
        self.assertEqual(srv.stats['gfs_cache_vencida_usada'], 1); self.assertEqual(mod.inferencias, 1)
        self.assertEqual(srv.estado()['proveedor']['ultimo_error']['tipo'], 'ProveedorNoDisponible')

    def test_429_sin_cache_o_cache_que_no_cubre_es_no_disponible(self):
        srv, cli, mod, reloj = armar()
        cli.fallos.append(ProveedorNoDisponible('HTTP 429', 300, 429))
        with self.assertRaises(ServicioNoDisponible): srv.ventana('vivo', reloj.ahora(), 72)
        srv.ventana('vivo', reloj.ahora(), 72)                        # el proveedor vuelve
        reloj.avanzar(12)                                              # la caché ya no cubre 72 h desde ahora
        cli.fallos.append(ProveedorNoDisponible('HTTP 429', 300, 429))
        with self.assertRaises(ServicioNoDisponible): srv.ventana('vivo', reloj.ahora(), 72)
        self.assertEqual(mod.inferencias, 1)

    def test_reinicio_reutiliza_caches_en_disco(self):
        srv, cli, mod, reloj = armar()
        srv.ventana('vivo', reloj.ahora(), 72)
        srv2 = ServicioMeteo(srv.cfg, cliente=cli, modelo=ModeloFalso(), reloj=reloj)
        b, _ = srv2.ventana('vivo', reloj.ahora(), 72)
        self.assertEqual(cli.stats['descargas'], 1); self.assertEqual(srv2.modelo.inferencias, 0)
        self.assertEqual(srv2.stats['bloque_cache_disco'], 1)

    def test_la_version_del_modelo_separa_predicciones(self):
        srv, cli, mod, reloj = armar()
        srv.ventana('vivo', reloj.ahora(), 72)
        class Otro(ModeloFalso):
            @property
            def version(self): return 'otro-0002'
        srv2 = ServicioMeteo(srv.cfg, cliente=cli, modelo=Otro(), reloj=reloj)
        b, _ = srv2.ventana('vivo', reloj.ahora(), 72)
        self.assertEqual(srv2.modelo.inferencias, 1); self.assertEqual(b.model_version, 'otro-0002')
        self.assertEqual(cli.stats['descargas'], 1)                   # el GFS sí se comparte

    def test_vivo_nunca_usa_datos_historicos(self):
        srv, cli, mod, reloj = armar()
        cli.fallos.append(ProveedorNoDisponible('caído'))
        with self.assertRaises(ServicioNoDisponible): srv.ventana('vivo', reloj.ahora(), 72)
        self.assertEqual(srv.stats['gfs_cache_vencida_usada'], 0)

    def test_cliente_real_con_429_simulado_extremo_a_extremo(self):
        cfg = config_prueba(reintentos=1, backoff_base_s=0.01, backoff_max_s=0.02)
        s = SesionFalsa([Respuesta(429), Respuesta(429)])               # metadatos: 429 -> enfriamiento
        cli = ClienteOpenMeteo(cfg, session=s)
        srv = ServicioMeteo(cfg, cliente=cli, modelo=ModeloFalso())
        with self.assertRaises(ServicioNoDisponible): srv.datos_vivo()
        self.assertGreater(cli.enfriamiento_restante(), 0); n = len(s.llamadas)
        with self.assertRaises(ServicioNoDisponible): srv.datos_vivo()
        self.assertEqual(len(s.llamadas), n)                           # en enfriamiento no se toca el proveedor


@unittest.skipUnless(HAY_DATOS, 'requiere data/static.npz y data/test.npz')
class TestHistoricoFalso(unittest.TestCase):
    def test_bloques_historicos_compartidos(self):
        srv, cli, mod, _ = armar()
        a, ia = srv.ventana('historico', '2024071505', 72)
        b, ib = srv.ventana('historico', '2024071505', 78)
        self.assertIs(a.ia, b.ia); self.assertEqual(mod.inferencias, 1); self.assertEqual(cli.stats['descargas'], 0)
        self.assertEqual(a.fuente, 'GFS oficial de la competencia'); self.assertEqual(a.modo, 'historico')
        with self.assertRaises(ServicioNoDisponible): srv.ventana('historico', '2024073100', 24)   # hueco de 25 h en test.npz


if __name__ == '__main__':
    unittest.main()
