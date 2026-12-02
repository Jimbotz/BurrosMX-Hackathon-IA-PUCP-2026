"""Utilidades de caché: claves estables, almacén en disco atómico (.npz con metadatos), LRU en memoria y single-flight."""
import hashlib
import json
import logging
import os
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)


def clave(**partes):
    """Hash estable (16 hex) de un dict JSON-serializable: fuente, parámetros, dominio, cobertura, versión…"""
    txt = json.dumps(partes, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(txt.encode()).hexdigest()[:16]


def huella(*arrays):
    """Identidad del contenido de arrays numpy (para no repetir inferencias con los mismos datos)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()[:16]


class AlmacenDisco:
    """Archivos <nombre>.npz con los arrays y un '__meta__' JSON. Escritura atómica (tmp + os.replace)."""
    def __init__(self, carpeta):
        self.carpeta = Path(carpeta)

    def ruta(self, nombre): return self.carpeta / f'{nombre}.npz'

    def guardar(self, nombre, arrays, meta):
        self.carpeta.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.carpeta, suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as f:
                np.savez_compressed(f, __meta__=np.array(json.dumps(meta, default=str)), **arrays)
            os.replace(tmp, self.ruta(nombre))
        except BaseException:
            Path(tmp).unlink(missing_ok=True); raise

    def cargar(self, nombre):
        p = self.ruta(nombre)
        if not p.is_file(): return None
        try:
            with np.load(p, allow_pickle=False) as d:
                meta = json.loads(str(d['__meta__']))
                return {k: d[k] for k in d.files if k != '__meta__'}, meta
        except Exception as e:                       # archivo dañado o de otra versión: se ignora y se recalcula
            LOG.warning('Caché ilegible %s: %s', p.name, e)
            return None

    def actualizar_meta(self, nombre, cambios):
        got = self.cargar(nombre)
        if got: arrays, meta = got; meta.update(cambios); self.guardar(nombre, arrays, meta)


class LRU:
    def __init__(self, maximo):
        self.maximo, self._d, self._lock = maximo, OrderedDict(), threading.Lock()

    def get(self, k):
        with self._lock:
            if k not in self._d: return None
            self._d.move_to_end(k); return self._d[k]

    def put(self, k, v):
        with self._lock:
            self._d[k] = v; self._d.move_to_end(k)
            while len(self._d) > self.maximo: self._d.popitem(last=False)

    def __len__(self): return len(self._d)

    def claves(self):
        with self._lock: return list(self._d)


class _Vuelo:
    def __init__(self): self.evento, self.resultado, self.error = threading.Event(), None, None


class SingleFlight:
    """Solicitudes simultáneas con la misma clave comparten UNA ejecución de `fn`.
    Con `timeout`, quien espera se rinde (TimeoutError) pero la ejecución sigue y deja su resultado en caché."""
    def __init__(self):
        self._lock, self._vuelos = threading.Lock(), {}

    def en_curso(self, k):
        with self._lock: return k in self._vuelos

    def hacer(self, k, fn, timeout=None):
        with self._lock:
            v = self._vuelos.get(k); lider = v is None
            if lider: v = self._vuelos[k] = _Vuelo()
        if lider:
            def correr():
                try: v.resultado = fn()
                except BaseException as e: v.error = e
                finally:
                    with self._lock: self._vuelos.pop(k, None)
                    v.evento.set()
            if timeout is None: correr()
            else: threading.Thread(target=correr, name=f'vuelo-{k}', daemon=True).start()
        if not v.evento.wait(timeout):
            raise TimeoutError(f'La operación {k} sigue en curso.')
        if v.error is not None: raise v.error
        return v.resultado
