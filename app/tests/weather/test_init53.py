"""INIT53 (modelo de Kaggle) en /api/meteo/grid?model=init53: los correctores ejecutados en el servidor reproducen la
submission archivada, la grilla lleva su identidad y solo se ofrece en histórico. CORS solo para los orígenes permitidos."""
import http.client
import os
import tempfile
import threading
import unittest

os.environ.setdefault('ANDESGUARD_CACHE_DIR', tempfile.mkdtemp(prefix='andesguard-init53-'))

import numpy as np  # noqa: E402

from _comun import HAY_DATOS  # noqa: E402
from test_grid_sectores import armar, error, q  # noqa: E402
from weather import api as A, init53 as I  # noqa: E402

try:
    import scipy  # noqa: F401
    HAY_SCIPY = True
except ImportError:
    HAY_SCIPY = False


@unittest.skipUnless(HAY_DATOS and HAY_SCIPY, 'requiere data/static.npz, data/test.npz y scipy')
class TestInit53(unittest.TestCase):
    def test_correctores_reproducen_la_submission(self):
        a = I.archivo()
        with np.load(I.ARCHIVO) as z: ref = z['init53']
        self.assertEqual(a['ia'].shape, (8, 70, 35, 4))
        self.assertLess(float(np.abs(a['ia'] - ref).max()), 1e-7)
        self.assertTrue(a['version'].startswith('init53-'))

    def test_grid_init53_identidad_y_horas(self):
        srv = armar()[0]
        r = A.grid_meteo(q(variable='temperature_c', source='ia', mode='historico', model='init53',
                           time='2024-07-15T12:00:00Z'), srv)
        m = r['meta']
        self.assertEqual((m['model_version'], m['model_name'], m['resolution_km']), (I.archivo()['version'], I.NOMBRE, 3))
        self.assertEqual((len(r['latitudes']), len(r['longitudes'])), (70, 35))
        t = I.archivo()['ia'][4, ..., 1] - 273.15                       # 12 UTC = índice 4; fila 0 = sur
        self.assertAlmostEqual(r['values'][0][0], round(float(t[0, 0]), 2), places=2)
        # Hora fuera del archivo (no es múltiplo de 3 h del 15 jul) -> 400 con las horas válidas
        e = error(A.grid_meteo, q(variable='temperature_c', source='ia', mode='historico', model='init53',
                                  time='2024-07-15T13:00:00Z'), srv)
        self.assertEqual((e.estado, e.codigo), (400, 'time_out_of_range'))

    def test_init53_solo_ia_historico(self):
        for extra in (dict(source='gfs', mode='historico'), dict(source='ia', mode='vivo'), dict(model='r13', mode='historico')):
            e = error(A.validar_grid, q(variable='temperature_c', **{'model': 'init53', **extra}))
            self.assertIn('model', {d['field'] for d in e.detalles})


class TestCors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import senderismo
        cls.srv = senderismo.Servidor(('127.0.0.1', 0), senderismo.App)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls): cls.srv.shutdown(); cls.srv.server_close()

    def pedir(self, metodo, ruta, origen):
        c = http.client.HTTPConnection(*self.srv.server_address, timeout=10)
        c.request(metodo, ruta, headers={'Origin': origen})
        r = c.getresponse(); r.read(); c.close()
        return r.status, r.getheader('Access-Control-Allow-Origin')

    def test_preflight_y_origenes(self):
        self.assertEqual(self.pedir('OPTIONS', '/api/meteo/puntos', 'https://localhost'), (204, 'https://localhost'))
        self.assertEqual(self.pedir('OPTIONS', '/api/meteo/puntos', 'https://otro.example')[0], 403)
        self.assertEqual(self.pedir('GET', '/api/meteo/nada', 'https://localhost'), (404, 'https://localhost'))
        self.assertEqual(self.pedir('GET', '/api/meteo/nada', 'https://otro.example'), (404, None))


if __name__ == '__main__':
    unittest.main()
