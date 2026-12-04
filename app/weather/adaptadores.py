"""Adaptadores de carga: convierten los artefactos de un miembro (pesos, estadísticas, configuración) en un objeto con
`predecir(X, t) -> (n,70,35,4)` en unidades físicas. Están desacoplados de la combinación (combinacion.py) y de los
endpoints.

Estado (ver docs/MODEL_INTEGRATION.md):
  corrida12      IMPLEMENTADO Y PROBADO con pesos reales (los 7 miembros del R13 compacto).
  corrida14      interfaz preparada: modelo_r14.Corrida14 (ramas R14–R17, P17B, DATA*) no está en esta rama y no
                 hay pesos disponibles; mismo contrato de constructor y `predecir` que Corrida12 según su código.
  corrida_torch  genérico para cualquier clase con el contrato de Corrida8 (carpeta, st=, dev=) -> .predecir(X, t);
                 la clase se indica en `cargador`. Sin pesos reales distintos del R13: pendiente de validación.
  cpu_r14        interfaz preparada: modelo_r14_cpu.CorridaCPU14(carpeta, st=) (args.json + stats.npz).
  cpu_r6         interfaz preparada: modelo_r6_cpu.predict(X, t, st, s, cfg) con kernel_state.npz.
  cpu_r7         interfaz preparada: modelo_r7_cpu.predict con eof_state.joblib. Es pickle: puede ejecutar código al
                 cargarse; exige sha256 declarado y verificado (integridad) Y «permitir_pickle: true» en el miembro
                 (autorización explícita de una procedencia confiable). El sha256 no hace seguro un pickle.

Ningún adaptador «inventa» inferencia: solo delega en el código de entrenamiento del equipo. Un adaptador sin
módulo o sin dependencias se rechaza en la validación estática (validar_modelo.py), antes de cargar nada.
"""
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from .config import ROOT

# Cadena de módulos de la que depende Corrida12 (sus hashes entran en la huella de inferencia).
CODIGO_R12 = ('modelo.py', 'modelo_r6.py', 'modelo_r7.py', 'modelo_r8.py', 'modelo_r9.py', 'modelo_r12.py')
# Claves de stats.npz que usa Corrida8.predecir (normalización de entrada/salida y escala del residuo).
CLAVES_STATS_CORRIDA = ('mu_x', 'sd_x', 'mu_y', 'sd_y', 'base', 'scale', 'static')


class ErrorAdaptador(RuntimeError):
    """Adaptador desconocido, mal configurado o que no pudo cargar sus artefactos."""


def origen_modulo(nombre):
    """Archivo desde el que se importaría `nombre` (None si no se encuentra)."""
    try:
        e = importlib.util.find_spec(nombre)
        return e.origin if e is not None else None
    except (ImportError, ValueError): return None


def torch_carga_segura():
    """torch.load usa weights_only=True por defecto desde torch 2.6 (solo tensores y tipos permitidos, sin ejecutar
    código del pickle). modelo_r8.Corrida8 llama a torch.load sin el argumento; no se modifica ese módulo base (cambiaría
    la huella y es código del equipo), así que se exige ese valor por defecto y se rechaza su desactivación por entorno."""
    import os
    import torch
    v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
    if v < (2, 6): raise ErrorAdaptador(f'torch {torch.__version__} carga pickles completos por defecto; se requiere torch ≥ 2.6.')
    if os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '').lower() in ('1', 'true', 'yes', 'on'):
        raise ErrorAdaptador('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD desactiva weights_only: no se cargan checkpoints así.')


def modulo_disponible(nombre):
    try: return importlib.util.find_spec(nombre) is not None
    except (ImportError, ValueError): return False


class Adaptador:
    nombre = ''
    VERSION = 1                          # súbela solo si cambia el resultado numérico del adaptador
    estado = 'interfaz_preparada'        # 'implementado_probado' | 'interfaz_preparada'
    artefactos = ('model.pt', 'stats.npz', 'args.json')
    dependencias = ('numpy',)
    cargador_defecto = None
    codigo_defecto = ()
    claves_stats = ()
    usa_pickle = False

    def __init__(self, nombre_miembro, carpeta, spec=None):
        self.miembro, self.carpeta, self.spec = nombre_miembro, Path(carpeta), dict(spec or {})
        self.cargador = self.spec.get('cargador') or self.cargador_defecto
        self.codigo = tuple(self.spec.get('codigo') or self.codigo_defecto)
        self.dependencias = tuple(self.dependencias) + tuple(self.spec.get('dependencias', ()))
        self.obj = None

    # ---- comprobaciones sin cargar pesos ------------------------------------------------------------------------
    def modulo(self): return self.cargador.rsplit('.', 1)[0] if self.cargador else None

    def faltan_dependencias(self):
        mods = list(self.dependencias) + ([self.modulo()] if self.modulo() else [])
        return [m for m in dict.fromkeys(mods) if not modulo_disponible(m)]

    def faltan_artefactos(self): return [f for f in self.artefactos if not (self.carpeta / f).is_file()]

    def comprobar_config(self):
        """Lista de problemas de configuración legibles sin cargar pesos (args.json, claves de stats.npz)."""
        prob = []
        if 'args.json' in self.artefactos and (self.carpeta / 'args.json').is_file():
            try: json.loads((self.carpeta / 'args.json').read_text(encoding='utf-8'))
            except ValueError as e: prob.append(f'args.json ilegible: {e}')
        if self.claves_stats and (self.carpeta / 'stats.npz').is_file():
            try:
                with np.load(self.carpeta / 'stats.npz', allow_pickle=False) as z: claves = set(z.files)
                faltan = [k for k in self.claves_stats if k not in claves]
                if faltan: prob.append(f'stats.npz sin {", ".join(faltan)}')
            except Exception as e: prob.append(f'stats.npz ilegible: {e}')
        return prob

    def identidad(self):
        return dict(adaptador=self.nombre, version=self.VERSION, cargador=self.cargador, codigo=list(self.codigo))

    # ---- carga e inferencia -------------------------------------------------------------------------------------
    def _clase(self):
        if not self.cargador: raise ErrorAdaptador(f'{self.miembro}: el adaptador {self.nombre} necesita «cargador».')
        mod, cls = self.cargador.rsplit('.', 1)
        try: return getattr(importlib.import_module(mod), cls)
        except (ImportError, AttributeError) as e:
            raise ErrorAdaptador(f'{self.miembro}: no se pudo importar {self.cargador} ({e}).') from e

    def cargar(self, st, dev='cpu'): raise NotImplementedError

    def predecir(self, X, t):
        if self.obj is None: raise ErrorAdaptador(f'{self.miembro}: el adaptador no está cargado.')
        return self.obj.predecir(X, t)


class Corrida(Adaptador):
    """Contrato de modelo_r8.Corrida8 y descendientes: Clase(carpeta, st=static, dev=...) con .predecir(X, t)."""
    claves_stats = CLAVES_STATS_CORRIDA
    dependencias = ('numpy', 'pandas', 'torch')

    def cargar(self, st, dev='cpu'):
        faltan = self.faltan_artefactos()
        if faltan: raise FileNotFoundError(f'Faltan artefactos de {self.miembro}: {", ".join(faltan)} en {self.carpeta}.')
        torch_carga_segura()                     # model.pt se lee con torch.load(weights_only=True) (valor por defecto)
        self.obj = self._clase()(self.carpeta, st=st, dev=dev)
        return self.obj


class Corrida12(Corrida):
    nombre, estado = 'corrida12', 'implementado_probado'
    cargador_defecto, codigo_defecto = 'modelo_r12.Corrida12', CODIGO_R12


class Corrida14(Corrida):
    nombre = 'corrida14'
    cargador_defecto, codigo_defecto = 'modelo_r14.Corrida14', CODIGO_R12 + ('modelo_r14.py',)


class CorridaTorch(Corrida):
    """Genérico: la clase y su código se declaran en el manifiesto (`cargador`, `codigo`)."""
    nombre = 'corrida_torch'


class CPU14(Adaptador):
    nombre = 'cpu_r14'
    artefactos = ('args.json', 'stats.npz')
    cargador_defecto, codigo_defecto = 'modelo_r14_cpu.CorridaCPU14', ('modelo.py', 'modelo_r14_cpu.py')

    def cargar(self, st, dev='cpu'):
        faltan = self.faltan_artefactos()
        if faltan: raise FileNotFoundError(f'Faltan artefactos de {self.miembro}: {", ".join(faltan)}.')
        self.obj = self._clase()(self.carpeta, st=st)
        return self.obj


class _FuncionCPU(Adaptador):
    """Miembros CPU que exponen `predict(X, t, st, estado, cfg)` en un módulo (modelo_r6_cpu, modelo_r7_cpu)."""
    archivo_estado = ''

    def _estado(self): raise NotImplementedError

    def cargar(self, st, dev='cpu'):
        faltan = self.faltan_artefactos()
        if faltan: raise FileNotFoundError(f'Faltan artefactos de {self.miembro}: {", ".join(faltan)}.')
        if self.usa_pickle and not self.spec.get('permitir_pickle'):
            raise ErrorAdaptador(f'{self.miembro}: deserializar pickle/joblib requiere «permitir_pickle: true» explícito.')
        mod = importlib.import_module(self.modulo())
        cfg = json.loads((self.carpeta / 'args.json').read_text(encoding='utf-8')); s = self._estado()
        fn = getattr(mod, self.cargador.rsplit('.', 1)[1])

        class _Envoltorio:
            def predecir(_, X, t): return fn(X, np.asarray(t).astype(str), st, s, cfg)
        self.obj = _Envoltorio()
        return self.obj


class CPU6(_FuncionCPU):
    nombre = 'cpu_r6'
    artefactos = ('args.json', 'kernel_state.npz')
    dependencias = ('numpy', 'scipy', 'sklearn', 'pandas')
    cargador_defecto, codigo_defecto = 'modelo_r6_cpu.predict', ('modelo.py', 'modelo_r6.py', 'modelo_r6_cpu.py')

    def _estado(self): return dict(np.load(self.carpeta / 'kernel_state.npz', allow_pickle=False))


class CPU7(_FuncionCPU):
    nombre = 'cpu_r7'
    artefactos = ('args.json', 'eof_state.joblib')
    dependencias = ('numpy', 'scipy', 'sklearn', 'joblib', 'pandas')
    cargador_defecto, codigo_defecto = 'modelo_r7_cpu.predict', ('modelo.py', 'modelo_r6.py', 'modelo_r6_cpu.py', 'modelo_r7_cpu.py')
    usa_pickle = True    # joblib = pickle: puede ejecutar código. sha256 garantiza integridad, NO seguridad: además exige
                         # «permitir_pickle: true» (decisión humana sobre una procedencia confiable)

    def _estado(self):
        import joblib
        return joblib.load(self.carpeta / 'eof_state.joblib')


ADAPTADORES = {c.nombre: c for c in (Corrida12, Corrida14, CorridaTorch, CPU14, CPU6, CPU7)}
# Compatibilidad con el registro anterior (solo «cargador»): clase -> adaptador
POR_CARGADOR = {'modelo_r12.Corrida12': 'corrida12', 'modelo_r14.Corrida14': 'corrida14',
                'modelo_r14_cpu.CorridaCPU14': 'cpu_r14', 'modelo_r6_cpu.predict': 'cpu_r6', 'modelo_r7_cpu.predict': 'cpu_r7'}


def crear(nombre_miembro, carpeta, spec):
    nombre = spec.get('adaptador') or POR_CARGADOR.get(spec.get('cargador') or '', 'corrida_torch' if spec.get('cargador') else None)
    if nombre not in ADAPTADORES:
        raise ErrorAdaptador(f'{nombre_miembro}: adaptador desconocido {nombre!r} (disponibles: {", ".join(ADAPTADORES)}).')
    return ADAPTADORES[nombre](nombre_miembro, carpeta, spec)


def hash_codigo(rutas, raiz=ROOT):
    """{archivo: sha256} del código de inferencia; un archivo ausente queda como None (la validación lo rechaza)."""
    from .manifiesto import sha256_archivo
    return {r: (sha256_archivo(Path(raiz) / r) if (Path(raiz) / r).is_file() else None) for r in rutas}
