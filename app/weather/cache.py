"""Utilidades de caché: claves estables, almacén en disco atómico (.npz con metadatos), LRU en memoria y single-flight."""
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from contextlib import contextmanager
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


# Archivos que gestiona el almacén: solo estos se pueden borrar durante el mantenimiento (nunca datasets,
# checkpoints ni otros archivos que alguien deje en la carpeta).
PATRON_CACHE = re.compile(r'(gfs_vivo|gfs_archivo|pred)_[0-9a-f]{16}\.npz')
PATRON_TMP = re.compile(r'(\.andesguard-|tmp)[A-Za-z0-9_]{6,}\.tmp')
PREFIJO_TMP = '.andesguard-'


class AlmacenDisco:
    """Archivos <nombre>.npz con los arrays y un '__meta__' JSON. Escritura atómica (tmp + os.replace).

    Garantías:
      - Un lector nunca ve un archivo a medio escribir (os.replace es atómico en el mismo sistema de archivos, también
        entre procesos).
      - En un proceso, el mantenimiento no borra archivos que otro hilo está leyendo o escribiendo (contador de uso
        bajo el mismo lock) ni los temporales que este proceso tiene abiertos.
      - Entre procesos no hay coordinación: los temporales solo se borran si llevan más de `tmp_edad_s` sin cambios y
        los obsoletos solo tras un periodo de gracia. En Linux, un archivo borrado mientras otro proceso lo lee sigue
        siendo legible por ese proceso hasta que lo cierra.
    """
    def __init__(self, carpeta):
        self.carpeta = Path(carpeta)
        self._lock = threading.Lock()
        self._en_uso = Counter()                   # nombre -> operaciones en curso en este proceso
        self._tmp_propios = set()
        self.stats = Counter()
        self.ultimo_mantenimiento = None

    def ruta(self, nombre): return self.carpeta / f'{nombre}.npz'

    @contextmanager
    def usando(self, nombre):
        with self._lock: self._en_uso[nombre] += 1
        try: yield
        finally:
            with self._lock:
                self._en_uso[nombre] -= 1
                if self._en_uso[nombre] <= 0: del self._en_uso[nombre]

    def en_uso(self, nombre):
        with self._lock: return self._en_uso.get(nombre, 0) > 0

    def guardar(self, nombre, arrays, meta):
        with self.usando(nombre):
            try:
                self.carpeta.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=self.carpeta, prefix=PREFIJO_TMP, suffix='.tmp')
            except OSError:
                self.stats['errores_escritura'] += 1; raise
            with self._lock: self._tmp_propios.add(tmp)
            try:
                with os.fdopen(fd, 'wb') as f:
                    np.savez_compressed(f, __meta__=np.array(json.dumps(meta, default=str)), **arrays)
                os.replace(tmp, self.ruta(nombre))
                self.stats['escrituras'] += 1
            except BaseException:
                self.stats['errores_escritura'] += 1
                Path(tmp).unlink(missing_ok=True); raise
            finally:
                with self._lock: self._tmp_propios.discard(tmp)

    def cargar(self, nombre):
        p = self.ruta(nombre)
        with self.usando(nombre):
            try: st = p.stat()
            except OSError: return None
            try:
                with np.load(p, allow_pickle=False) as d:
                    meta = json.loads(str(d['__meta__']))
                    out = {k: d[k] for k in d.files if k != '__meta__'}, meta
            except Exception as e:                       # archivo dañado o de otra versión: se descarta y se recalcula
                LOG.warning('Caché ilegible %s: %s', p.name, e)
                self._descartar_corrupto(p, st)
                return None
            self.stats['lecturas'] += 1
            try: os.utime(p)                              # mtime = último uso (para la retención y el límite de tamaño)
            except OSError: pass
            return out

    def _descartar_corrupto(self, p, st):
        """Borra un archivo ilegible solo si sigue siendo el mismo (otro hilo/proceso pudo reemplazarlo ya por uno sano)."""
        try:
            ahora = p.stat()
            if (ahora.st_ino, ahora.st_mtime_ns, ahora.st_size) == (st.st_ino, st.st_mtime_ns, st.st_size):
                p.unlink(); self.stats['corruptos_descartados'] += 1
        except OSError:
            pass

    def actualizar_meta(self, nombre, cambios):
        got = self.cargar(nombre)
        if got: arrays, meta = got; meta.update(cambios); self.guardar(nombre, arrays, meta)

    # ---- mantenimiento ----------------------------------------------------------------------------------------
    def leer_meta(self, p):
        """Solo el '__meta__' (lectura liviana: no descomprime los arrays). Lanza excepción si el archivo está dañado."""
        with np.load(p, allow_pickle=False) as d:
            return json.loads(str(d['__meta__']))

    def inventario(self):
        """(archivos de caché, temporales) gestionados por este almacén, con tamaño y mtime."""
        cache, tmps = [], []
        if not self.carpeta.is_dir(): return cache, tmps
        for p in self.carpeta.iterdir():
            try:
                if not p.is_file() or p.is_symlink(): continue
                st = p.stat()
            except OSError:
                continue
            if PATRON_CACHE.fullmatch(p.name): cache.append((p, st.st_size, st.st_mtime))
            elif PATRON_TMP.fullmatch(p.name): tmps.append((p, st.st_size, st.st_mtime))
        return cache, tmps

    def tamano(self):
        cache, tmps = self.inventario()
        return len(cache), sum(x[1] for x in cache) + sum(x[1] for x in tmps)

    def mantener(self, max_bytes, retencion_s, tmp_edad_s, gracia_s, protegidos=(), obsoleto=None, ahora=None):
        """Aplica la política de almacenamiento y devuelve un informe.

        Orden: temporales abandonados -> archivos dañados -> obsoletos (fuera del periodo de gracia) -> prescindibles
        más antiguos que la retención -> si aún se supera `max_bytes`, prescindibles por último uso (más antiguo
        primero). Nunca se borran archivos protegidos ni en uso. `obsoleto(nombre, meta)` devuelve un motivo o None.
        """
        t0 = time.time(); ahora = time.time() if ahora is None else ahora
        protegidos = set(protegidos)
        cache, tmps = self.inventario()
        antes_n, antes_b = len(cache), sum(x[1] for x in cache) + sum(x[1] for x in tmps)
        borrados, liberado, errores = Counter(), 0, 0

        def borrar(p, tam, motivo):
            nonlocal liberado, errores
            nombre = p.name[:-4] if p.name.endswith('.npz') else p.name
            with self._lock:                               # misma sección crítica que `usando`: no borra lo que se usa
                if self._en_uso.get(nombre, 0) > 0 or str(p) in self._tmp_propios: return False
                try: p.unlink()
                except FileNotFoundError: return True
                except OSError as e:
                    errores += 1; LOG.warning('Mantenimiento de caché: no se pudo borrar %s: %s', p.name, e); return False
            borrados[motivo] += 1; liberado += tam
            return True

        for p, tam, mt in tmps:
            if ahora - mt > tmp_edad_s: borrar(p, tam, 'temporal_abandonado')
        vivos = []
        for p, tam, mt in cache:
            nombre = p.name[:-4]
            if nombre in protegidos or self.en_uso(nombre):
                vivos.append((p, tam, mt, True)); continue
            try:
                meta = self.leer_meta(p)
            except Exception:
                if borrar(p, tam, 'corrupto'): self.stats['corruptos_descartados'] += 1
                continue
            motivo = obsoleto(nombre, meta) if obsoleto else None
            if motivo and ahora - mt > gracia_s:
                if borrar(p, tam, motivo): continue
            if ahora - mt > retencion_s:
                if borrar(p, tam, 'retencion'): continue
            vivos.append((p, tam, mt, False))
        total = sum(x[1] for x in vivos) + sum(x[1] for x in self.inventario()[1])
        for p, tam, mt, prot in sorted(vivos, key=lambda x: x[2]):
            if total <= max_bytes: break
            if prot: continue
            if borrar(p, tam, 'limite_tamano'): total -= tam
        despues_n, despues_b = self.tamano()
        informe = dict(at=ahora, files_before=antes_n, bytes_before=antes_b, files_after=despues_n, bytes_after=despues_b,
                       removed=dict(borrados), freed_bytes=liberado, over_limit=despues_b > max_bytes, errors=errores,
                       duration_s=round(time.time() - t0, 4))
        if informe['over_limit']:
            LOG.warning('Caché meteorológica por encima del límite (%d > %d bytes): solo quedan archivos protegidos o en uso.',
                        despues_b, max_bytes)
        self.stats['mantenimientos'] += 1
        for k, v in borrados.items(): self.stats[f'borrados_{k}'] += v
        self.stats['bytes_liberados'] += liberado
        self.ultimo_mantenimiento = informe
        return informe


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

    def valores(self):
        """Copia de los valores, del más reciente al más antiguo, sin alterar el orden LRU."""
        with self._lock: return list(reversed(self._d.values()))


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
