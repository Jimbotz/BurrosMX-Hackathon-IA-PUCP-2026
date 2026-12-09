"""Integración con el ensamble R13 real (CPU) y los datos oficiales: paridad con la referencia de la fase 1
(golden, generado desde el commit b920eae), endpoints HTTP existentes, concurrencia real e intercambio de modelo."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

os.environ.setdefault('ANDESGUARD_CACHE_DIR', tempfile.mkdtemp(prefix='andesguard-integ-'))   # caché limpia

import numpy as np  # noqa: E402

from _comun import GOLDEN, HAY_DATOS, ROOT  # noqa: E402

# Diferencias INTENCIONALES respecto de la fase 1 (no son regresiones):
#  - senderismo meta.segundos: ahora es el tiempo de inferencia del bloque compartido (más horas), no de 123 h.
#  - quema meta.gfs_utc / meta.inferencia: rango y tiempos del bloque compartido; meta.generado: hora de ejecución.
INTENCIONALES_SENDA = {'segundos'}
#  - senderismo meta.modeloId / meta.modeloVersion: identidad del modelo activo (fase 6B, campos añadidos).
AÑADIDOS_SENDA = {'modeloId', 'modeloVersion'}
INTENCIONALES_QUEMA = {'generado', 'gfs_utc', 'inferencia'}


@unittest.skipUnless(HAY_DATOS, 'requiere data/static.npz y data/test.npz')
class TestIntegracion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import senderismo, quema_segura
        from _comun import servicio_r13
        cls.S, cls.Q, cls.srv = senderismo, quema_segura, servicio_r13()

    # ---- paridad con la fase 1 ---------------------------------------------------------------------------------
    @unittest.skipUnless((GOLDEN / 'pronostico_laguna69_historico.json').is_file(), 'sin golden de la fase 1')
    def test_paridad_senda_todas_las_rutas(self):
        for rid in self.S.ROUTES:
            r = json.loads(json.dumps(self.S.route_forecast(rid, 'historico')))
            g = json.loads((GOLDEN / f'pronostico_{rid}_historico.json').read_text(encoding='utf-8'))
            self.assertEqual(r['puntos'], g['puntos'], rid)
            for k in ('ia', 'gfs'):
                self.assertEqual(np.array(r[k]).shape, np.array(g[k]).shape)
                self.assertEqual(float(np.abs(np.array(r[k]) - np.array(g[k])).max()), 0.0, f'{rid}/{k}')
            self.assertEqual(set(r['meta']), set(g['meta']) | AÑADIDOS_SENDA)
            self.assertEqual((r['meta']['modeloId'], r['meta']['modeloVersion']), (self.srv.modelo.id, self.srv.modelo.version))
            for k in set(g['meta']) - INTENCIONALES_SENDA: self.assertEqual(r['meta'][k], g['meta'][k], f'{rid}/meta/{k}')

    @unittest.skipUnless((GOLDEN / 'quema_salidas_2024-07-15.json').is_file(), 'sin golden de la fase 1')
    def test_paridad_quema_segura(self):
        o = json.loads(json.dumps(self.Q.salidas('historico', '2024-07-15'), ensure_ascii=False))
        g = json.loads((GOLDEN / 'quema_salidas_2024-07-15.json').read_text(encoding='utf-8'))
        for k in ('horas', 'localidades', 'mapa'): self.assertEqual(o[k], g[k], k)
        self.assertEqual(set(o['meta']), set(g['meta']))
        for k in set(g['meta']) - INTENCIONALES_QUEMA: self.assertEqual(o['meta'][k], g['meta'][k], f'meta/{k}')
        self.assertEqual(o['meta']['inferencia']['redes'], g['meta']['inferencia']['redes'])

    # ---- servicio con el modelo real ---------------------------------------------------------------------------
    def test_modelo_real_carga_una_vez_con_concurrencia(self):
        m = self.srv.modelo
        hs = [threading.Thread(target=m.cargar) for _ in range(8)]
        [h.start() for h in hs]; [h.join() for h in hs]
        self.assertEqual(m.cargas, 1); self.assertTrue(m.version.startswith('r13-'))

    def test_peticiones_simultaneas_reales_una_inferencia(self):
        n0 = self.srv.stats['inferencias']
        res, err = [], []
        def pedir(rid):
            try: res.append(self.S.route_forecast(rid, 'historico')['meta']['modelos'])
            except Exception as e: err.append(e)
        # fecha distinta de la del golden -> bloque nuevo, pedido a la vez por 7 rutas y QuemaSegura
        hs = [threading.Thread(target=pedir, args=(rid,)) for rid in self.S.ROUTES]
        orig = self.S.ARCHIVE
        try:
            self.S.ARCHIVE = orig.replace(day=20)
            hs.append(threading.Thread(target=lambda: self.Q.salidas('historico', '2024-07-20')))
            [h.start() for h in hs]; [h.join() for h in hs]
        finally:
            self.S.ARCHIVE = orig
        self.assertEqual(err, []); self.assertEqual(res, [7] * 7)
        self.assertEqual(self.srv.stats['inferencias'] - n0, 1)

    def test_quema_segura_usa_pesos_versionados(self):
        redes = self.Q.redes()
        self.assertEqual(sum(map(len, redes.values())), 7)           # antes: FileNotFoundError en train/runs/

    def test_intercambio_de_modelo_por_registro(self):
        from weather.inference import desde_registro
        reg = json.loads((ROOT / 'models' / 'registry.json').read_text(encoding='utf-8'))
        reg['modelos']['r13_copia'] = dict(reg['modelos']['r13']); reg['activo'] = 'r13_copia'
        d = tempfile.mkdtemp(); p = os.path.join(d, 'registry.json')
        with open(p, 'w') as f: json.dump(reg, f)
        # La autorización del r13 está vinculada a SU identidad: la copia (otro id, otra model_version) se rechaza
        from weather.inference import ActivacionRechazada
        with self.assertRaises(ActivacionRechazada): desde_registro(p)
        # Informe operativo SIMULADO para la copia (registro temporal, ruta absoluta): solo prueba el intercambio
        import hashlib
        from weather.inference import EnsambleFamilias
        v = EnsambleFamilias('r13_copia', reg['modelos']['r13_copia']).version
        inf = os.path.join(d, 'informe.json')
        with open(inf, 'w') as f: json.dump(dict(tipo='estatica+inferencia', ok=True, validacion_operativa=True, model_version=v,
                                                 inferencia=dict(ok=True, version=v), simulado_para_pruebas=True), f)
        reg['modelos']['r13_copia']['activacion'] = dict(permitida=True, model_version_validada=v, informe_operativo=dict(
            archivo=inf, sha256=hashlib.sha256(open(inf, 'rb').read()).hexdigest()))
        with open(p, 'w') as f: json.dump(reg, f)
        m = desde_registro(p)
        self.assertEqual(m.id, 'r13_copia'); self.assertTrue(m.version.startswith('r13_copia-'))
        self.assertEqual(m.version.split('-')[1], self.srv.modelo.version.split('-')[1])   # mismos archivos

    # ---- endpoints HTTP existentes -----------------------------------------------------------------------------
    def _servidor(self, App):
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), App)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close); self.addCleanup(httpd.shutdown)
        return f'http://127.0.0.1:{httpd.server_address[1]}'

    def _get(self, url):
        try:
            with urllib.request.urlopen(url, timeout=120) as r: return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_http_senderismo(self):
        base = self._servidor(self.S.App)
        st, h, body = self._get(base + '/api/pronostico/laguna69?modo=historico')
        self.assertEqual(st, 200); self.assertIn('application/json', h['Content-Type'])
        r = json.loads(body)
        if (GOLDEN / 'pronostico_laguna69_historico.json').is_file():
            g = json.loads((GOLDEN / 'pronostico_laguna69_historico.json').read_text(encoding='utf-8'))
            self.assertEqual(r['ia'], g['ia']); self.assertEqual(r['gfs'], g['gfs'])
        self.assertEqual(self._get(base + '/api/pronostico/no-existe')[0], 404)
        self.assertEqual(self._get(base + '/api/pronostico/laguna69?modo=otro')[0], 400)
        self.assertEqual(self._get(base + '/index.html')[0], 200)           # estáticos
        self.assertEqual(self._get(base + '/teselas/satelite/99/0/0.png')[0], 404)   # teselas: ruta inválida

    def test_http_quema_segura(self):
        base = self._servidor(self.Q.App)
        st, _, body = self._get(base + '/api/salidas?modo=historico&fecha=2024-07-15')
        self.assertEqual(st, 200); o = json.loads(body)
        self.assertEqual(len(o['localidades']), 10)
        self.assertEqual(self._get(base + '/api/salidas?modo=raro')[0], 500)  # contrato existente: 500 con {error}


if __name__ == '__main__':
    unittest.main()
