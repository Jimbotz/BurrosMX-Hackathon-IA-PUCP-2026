"""INIT53 en vivo: el modelo enviado a Kaggle (0.52746 público) sobre el GFS actual.

INIT53 = FUSION41 (214 redes en 15 etapas) + correctores congelados. Lo ejecuta el motor de la entrega del equipo
(train/reproducibility/fusion41_engine.py): verifica cada checkpoint contra los sha256 originales de
evidence/*.json y corre cada grupo de redes en un proceso aparte. Paridad histórica del motor con la submission:
evidence/full_replay_report.json (HISTORICAL_PARITY_WITHIN_DIAGNOSTIC_TOLERANCE).

El motor solo pronostica las horas que evalúa Kaggle (00, 03, …, 21 UTC). Las horas intermedias se interpolan
linealmente entre esas salidas: es una capa del producto, no evaluada en Kaggle.
"""
import hashlib
import json
import os
import sys
import threading
import time
from functools import cached_property
from pathlib import Path

import numpy as np

from . import manifiesto as M
from .config import ROOT, config
from .inference import ModeloMeteo, ModeloNoDisponible, Prediccion, horas_absolutas, validar_entrada, validar_salida

CODIGO = ('.py', '.json')       # lo que entra en la identidad del motor (código, recetas, manifiestos)


def _ruta(raiz, p, que):
    p = Path(p)
    if p.is_absolute() or '..' in p.parts: raise M.RutaNoAutorizada(f'{que}: ruta {str(p)!r} no permitida.')
    return Path(raiz) / p


def _motor(raiz, spec):
    """Importa fusion41_engine (añade su carpeta a sys.path, como pide la entrega). Importa torch."""
    d = str(_ruta(raiz, spec['motor'], 'motor'))
    if d not in sys.path: sys.path.insert(0, d)
    import fusion41_engine
    if sys.platform == 'darwin':
        # torch y LightGBM traen cada uno su libomp en macOS; dos copias en un worker lo cuelgan o lo cierran
        # (SIGSEGV). Los workers son procesos nuevos: así LightGBM usa la de torch.
        import torch
        os.environ['DYLD_LIBRARY_PATH'] = str(Path(torch.__file__).parent / 'lib')
    return fusion41_engine


def interpolar(p3, h3, h):
    """(len(h3),…) cada 3 h -> (len(h),…) por hora. Lineal entre salidas vecinas; fuera de ellas, la más cercana."""
    j = np.clip(np.searchsorted(h3, h, side='right') - 1, 0, len(h3) - 1); k = np.minimum(j + 1, len(h3) - 1)
    w = np.clip((h - h3[j]) / np.maximum(h3[k] - h3[j], 1), 0, 1).reshape(-1, *[1] * (p3.ndim - 1))
    return ((1 - w) * p3[j] + w * p3[k]).astype(np.float32)


class MotorINIT53(ModeloMeteo):
    def __init__(self, id, spec, raiz=ROOT, data_dir=None, **_):
        self.id, self.spec, self.raiz, self._data_dir = id, spec, Path(raiz), data_dir
        self.version_motor = spec.get('version', 'init53')
        self._motor, self._lock, self._inferir = None, threading.Lock(), threading.Lock()
        self.carga_s, self.cargas, self.respaldo_de = None, 0, None

    def _dir_datos(self): return Path(self._data_dir or config().data_dir)
    def _pesos(self): return [_ruta(self.raiz, p, 'pesos') for p in self.spec['pesos']]
    def _activos(self): return _ruta(self.raiz, self.spec['activos'], 'activos')

    @cached_property
    def _preflight(self):
        """(rutas elegidas, problemas, sin hash original): el motor busca los 214 miembros y verifica sus sha256.
        Se calcula una vez por proceso: hashea ~1,5 GB de pesos."""
        E = _motor(self.raiz, self.spec)
        elegidos, problemas, sin_hash = E.resolve_runs(self._pesos())
        # Los 8 miembros DATA01/DATA03 no tienen hash histórico: se exigen los del preflight del equipo.
        extra = json.loads(_ruta(self.raiz, 'evidence/preflight.json', 'preflight').read_text()).get('extra', {})
        for n in sin_hash:
            dec = (extra.get(n) or {}).get('hashes') or {}
            if not dec or any(M.sha256_archivo(Path(elegidos[n]) / f) != h for f, h in dec.items()):
                problemas[n] = 'sha256 distinto del preflight del equipo (evidence/preflight.json)'
        return elegidos, problemas, sin_hash

    def faltantes(self): return sorted(self._preflight[1])

    def validar(self, hashes=True):
        inf = M.Informe(self.id)
        st = self._dir_datos() / 'static.npz'
        try: E = _motor(self.raiz, self.spec)
        except (ImportError, M.RutaNoAutorizada) as e:
            inf.error('motor', f'No se pudo importar el motor de INIT53: {e}'); return inf
        if not st.is_file(): inf.error('static_ausente', 'Falta data/static.npz.')
        elif M.sha256_archivo(st) != E.DATA_HASH['static.npz']: inf.error('static_hash', 'static.npz no es el oficial.')
        if not (Path(E.R) / 'correctores' / 'static.npz').is_file():   # los correctores lo leen de su carpeta
            inf.error('static_correctores', f'Falta {self.spec["motor"]}/correctores/static.npz: cópialo de data/static.npz.')
        if not (self._activos() / 'fit_manifest.json').is_file():
            inf.error('activos', f'Faltan los activos del motor en {self.spec["activos"]}: genera con '
                                 f'python {self.spec["motor"]}/fusion41_engine.py --freeze-only --data data --assets {self.spec["activos"]}')
        elegidos, problemas, sin_hash = self._preflight
        if problemas:
            inf.error('artefactos_ausentes', f'{len(problemas)} de {len(E.ALL)} miembros sin pesos válidos '
                                             f'(p. ej. {", ".join(sorted(problemas)[:5])}).')
        inf.comprobaciones.update(miembros_total=len(E.ALL), miembros_disponibles=len(elegidos) - len(set(problemas) & set(elegidos)),
                                  hashes_verificados=hashes and not problemas, sin_hash_original=sin_hash,
                                  contrato_io=True, dependencias_ok=True, combinacion_ok=True)
        return inf

    @property
    def version(self): return f'{self.id}-{self.huella()[:12]}'

    def huella(self):
        """sha256 de lo que cambia la predicción: código del motor, pesos elegidos, activos, static.npz e interpolación."""
        if not hasattr(self, '_huella'):
            elegidos, problemas, _ = self._preflight
            if problemas: raise FileNotFoundError(f'Faltan {len(problemas)} miembros de FUSION41.')
            motor = _ruta(self.raiz, self.spec['motor'], 'motor')
            ident = dict(esquema='motor-init53-1', version=self.version_motor, interpolacion='lineal-3h',
                         contrato=M.CONTRATO, contexto=M.CONTEXTO_SERVICIO,
                         static=M.sha256_archivo(self._dir_datos() / 'static.npz'),
                         codigo={str(p.relative_to(motor)): M.sha256_archivo(p) for p in sorted(motor.rglob('*'))
                                 if p.suffix in CODIGO and '__pycache__' not in p.parts},
                         activos=M.sha256_archivo(self._activos() / 'fit_manifest.json'),
                         pesos={n: {f.name: M.sha256_archivo(f) for f in sorted(Path(d).iterdir()) if f.name in ('args.json', 'stats.npz', 'model.pt')}
                                for n, d in sorted(elegidos.items())})
            self._huella = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
        return self._huella

    def cargado(self): return self._motor is not None

    def cargar(self):
        with self._lock:
            if self._motor is None:
                inf = self.validar()
                if not inf.ok: raise ModeloNoDisponible('INIT53 no supera la validación: ' + '; '.join(e['mensaje'] for e in inf.errores))
                E = _motor(self.raiz, self.spec); t0 = time.time()
                # ponytail: CPU fijo (paridad medida en CPU/GPU); 'mps' o 'cuda' si el tiempo por bloque importa
                self._motor = E.FusionEngine(self._pesos(), self._activos(), self._dir_datos() / 'static.npz', device='cpu')
                self.carga_s, self.cargas = round(time.time() - t0, 3), self.cargas + 1
        return self._motor

    def predecir(self, X, t):
        X, t = validar_entrada(X, t)
        motor = self.cargar()
        h = horas_absolutas(t); k3 = np.flatnonzero(h % 3 == 0)
        if not len(k3): raise ValueError('El tramo GFS no incluye ninguna hora múltiplo de 3 UTC.')
        with self._inferir:                                # una inferencia a la vez: 214 redes, ~1 GB por grupo
            t0 = time.time()
            p3 = motor.predict(X, t, t[k3], version=self.version_motor)
            media = interpolar(p3, h[k3], h)
            seg = time.time() - t0
        validar_salida(media, len(X))
        # Sin dispersión entre familias: el grafo de FUSION41 entrega una sola salida.
        return Prediccion(media, np.zeros_like(media), seg)

    def info(self):
        s = self.spec
        try: version = self.version
        except (OSError, ImportError): version = None
        return dict(id=self.id, nombre=s.get('nombre', self.id), version=version, version_pesos=None, estado=s.get('estado'),
                    clase=s.get('clase'), descripcion=s.get('descripcion'), familias={}, n_familias=15, n_miembros=214,
                    adaptadores=['fusion41_engine'], combinacion='FUSION41 (15 etapas) + correctores ' + self.version_motor.upper(),
                    cargado=self.cargado(), carga_s=self.carga_s, metricas_verificadas=s.get('metricas_verificadas'),
                    validacion=s.get('validacion'), kaggle=s.get('kaggle'), referencia_historica=s.get('referencia_historica'),
                    respaldo_de=self.respaldo_de, metricas_declaradas=None)


if __name__ == '__main__':
    # Autocomprobación de la interpolación horaria (la única lógica propia de este módulo).
    p3 = np.array([0., 3., 9.])[:, None]; h3 = np.array([0, 3, 6])
    assert np.allclose(interpolar(p3, h3, np.arange(-1, 8))[:, 0], [0, 0, 1, 2, 3, 5, 7, 9, 9])
    print('interpolar OK')
