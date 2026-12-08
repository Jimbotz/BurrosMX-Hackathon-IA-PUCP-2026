"""Claves de caché, almacén en disco atómico, LRU y single-flight."""
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

import _comun  # noqa: F401  (rutas)
from weather import cache as C


class TestCache(unittest.TestCase):
    def test_clave_sensible_a_cada_parte(self):
        base = dict(fuente='om', sin_ajuste_altitud=True, past_hours=36, forecast_hours=96, lats=[1, 2], modelo='r13-a')
        k = C.clave(**base)
        self.assertEqual(k, C.clave(**dict(reversed(list(base.items())))))      # orden indiferente
        for campo, otro in [('fuente', 'otra'), ('sin_ajuste_altitud', False), ('past_hours', 24), ('forecast_hours', 84),
                            ('lats', [1, 3]), ('modelo', 'r13-b')]:
            self.assertNotEqual(k, C.clave(**dict(base, **{campo: otro})), campo)

    def test_huella_contenido(self):
        a = np.zeros((2, 3), np.float32)
        self.assertEqual(C.huella(a), C.huella(a.copy()))
        b = a.copy(); b[0, 0] = 1e-7
        self.assertNotEqual(C.huella(a), C.huella(b))

    def test_disco_atomico_y_archivo_danado(self):
        d = C.AlmacenDisco(tempfile.mkdtemp())
        d.guardar('x', dict(X=np.arange(4.0), t=np.array(['2024071500'])), dict(descargado=1.5))
        a, m = d.cargar('x')
        self.assertEqual(a['X'].tolist(), [0, 1, 2, 3]); self.assertEqual(m['descargado'], 1.5)
        self.assertEqual(list(Path(d.carpeta).glob('*.tmp')), [])
        d.actualizar_meta('x', dict(verificado=9)); self.assertEqual(d.cargar('x')[1]['verificado'], 9)
        d.ruta('roto').write_bytes(b'no es un npz')
        self.assertIsNone(d.cargar('roto')); self.assertIsNone(d.cargar('no-existe'))

    def test_lru(self):
        c = C.LRU(2); c.put('a', 1); c.put('b', 2); c.get('a'); c.put('c', 3)
        self.assertEqual(c.claves(), ['a', 'c']); self.assertIsNone(c.get('b'))

    def test_single_flight_una_ejecucion(self):
        sf, n, res = C.SingleFlight(), [0], []
        barrera = threading.Barrier(20)
        def lento():
            n[0] += 1; time.sleep(0.2); return 'ok'
        def pedir():
            barrera.wait(); res.append(sf.hacer('k', lento))
        hs = [threading.Thread(target=pedir) for _ in range(20)]
        [h.start() for h in hs]; [h.join() for h in hs]
        self.assertEqual(n[0], 1); self.assertEqual(res, ['ok'] * 20)

    def test_single_flight_error_y_timeout(self):
        sf = C.SingleFlight()
        with self.assertRaises(KeyError): sf.hacer('e', lambda: {}['x'])
        self.assertFalse(sf.en_curso('e'))
        with self.assertRaises(TimeoutError): sf.hacer('t', lambda: time.sleep(0.3) or 1, timeout=0.05)
        self.assertTrue(sf.en_curso('t')); time.sleep(0.4); self.assertFalse(sf.en_curso('t'))


if __name__ == '__main__':
    unittest.main()
