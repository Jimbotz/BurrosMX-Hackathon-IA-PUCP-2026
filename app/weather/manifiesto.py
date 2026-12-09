"""Registro y manifiestos de modelos meteorológicos: esquema, resolución de miembros, validación estática (sin cargar
pesos) y huella de inferencia.

Esquema (versión 2) documentado en docs/MODEL_INTEGRATION.md. Las entradas antiguas (solo clase/carpeta/cargador/
familias) siguen siendo válidas: se interpretan con valores por defecto y la validación emite un aviso.

La huella de inferencia (-> `model_version`) incluye SOLO lo que cambia una predicción:
  pesos y estadísticas y configuración de cada miembro (sha256 de sus artefactos), static.npz, adaptador (+ versión
  y sha256 del código de inferencia que importa), estrategia de combinación con sus pesos, contrato de entrada/salida
  y contexto temporal del preprocesado.
Excluye nombre, descripción, métricas, validación, Kaggle, procedencia y activación: corregir documentación o
métricas no invalida la caché.
"""
import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .config import CONTEXTO_FUTURO_H, CONTEXTO_INIT_H, CONTEXTO_PASADO_H, ROOT

VERSION_ESQUEMA = 2
VERSION_PREPROCESADO = 1     # validar_entrada/validar_salida + recorte de contexto del servicio (súbela si cambian)
CONTRATO = dict(
    entrada=dict(forma=[17, 13, 4], variables=['RH', 'T', 'U', 'V'], unidades=dict(RH='%', T='K', U='m/s', V='m/s'),
                 orientacion=dict(fila0='norte', col0='oeste'), tiempo='YYYYMMDDHH UTC'),
    salida=dict(forma=[70, 35, 4], variables=['RH', 'T', 'U', 'V'], unidades=dict(RH='%', T='K', U='m/s', V='m/s'),
                orientacion=dict(fila0='sur', col0='oeste'), tiempo='YYYYMMDDHH UTC'))
CONTEXTO_SERVICIO = dict(pasado_h=CONTEXTO_PASADO_H, futuro_h=CONTEXTO_FUTURO_H, init_h=CONTEXTO_INIT_H)
ESTADOS = ('provisional', 'candidato', 'definitivo', 'retirado', 'plantilla')
# Campos que NO afectan a la predicción (no entran en la huella)
DOCUMENTALES = ('nombre', 'descripcion', 'estado', 'metricas_verificadas', 'metricas_declaradas', 'referencia_historica',
                'kaggle', 'validacion', 'origen', 'activacion', 'notas', 'plantilla', 'version_modelo')

_HASH, _HASH_LOCK = {}, threading.Lock()


def sha256_archivo(p):
    """sha256 con caché por (ruta, tamaño, mtime): recalcula solo si el archivo cambió."""
    p = Path(p); s = p.stat(); k = (str(p.resolve()), s.st_size, s.st_mtime_ns)
    with _HASH_LOCK:
        if k in _HASH: return _HASH[k]
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    with _HASH_LOCK: _HASH[k] = h.hexdigest()
    return _HASH[k]


def leer_registro(ruta):
    reg = json.loads(Path(ruta).read_text(encoding='utf-8'))
    if not isinstance(reg.get('modelos'), dict): raise ValueError('Registro sin «modelos».')
    return reg


class RutaNoAutorizada(ValueError):
    """Ruta de artefactos, manifiesto o código fuera de los directorios autorizados."""


DIR_MODELOS = 'models'      # artefactos y manifiestos solo bajo <raiz>/models (resolviendo enlaces simbólicos)


def dentro(base, ruta):
    """True si `ruta` (resuelta, con enlaces simbólicos) está dentro de `base`."""
    try: Path(ruta).resolve().relative_to(Path(base).resolve()); return True
    except ValueError: return False


def ruta_modelos(raiz, p, que):
    """Ruta relativa bajo <raiz>/models; rechaza absolutas, '..' y enlaces que salgan de ahí."""
    p = Path(p)
    if p.is_absolute() or '..' in p.parts: raise RutaNoAutorizada(f'{que}: ruta {str(p)!r} no permitida (absoluta o con «..»).')
    r = Path(raiz) / p
    if not dentro(Path(raiz) / DIR_MODELOS, r): raise RutaNoAutorizada(f'{que}: {str(p)!r} queda fuera de {DIR_MODELOS}/.')
    return r


def ruta_codigo(raiz, p, que):
    """Archivo .py relativo a la raíz del repositorio (sin '..' ni absolutas, sin salir de la raíz)."""
    p = Path(p)
    if p.is_absolute() or '..' in p.parts or p.suffix != '.py' or not dentro(raiz, Path(raiz) / p):
        raise RutaNoAutorizada(f'{que}: código {str(p)!r} no permitido (debe ser un .py relativo dentro del repositorio).')
    return Path(raiz) / p


def cargar_spec(spec, raiz=ROOT):
    """Una entrada puede ser el manifiesto en línea o {"manifiesto": "models/<id>/manifest.json", ...}."""
    if 'manifiesto' in spec:
        base = json.loads(ruta_modelos(raiz, spec['manifiesto'], 'manifiesto').read_text(encoding='utf-8'))
        return {**base, **{k: v for k, v in spec.items() if k != 'manifiesto'}}
    return spec


@dataclass
class Miembro:
    nombre: str
    carpeta: Path
    spec: dict
    artefactos: dict = field(default_factory=dict)       # {archivo: {"sha256":..., "bytes":...}} declarados


def resolver(spec, raiz=ROOT):
    """(miembros ordenados, familias) a partir del manifiesto o de la entrada antigua."""
    arq = spec.get('arquitectura') or {}
    defecto = {k: v for k, v in dict(adaptador=arq.get('adaptador'), cargador=arq.get('cargador') or spec.get('cargador'),
                                      codigo=arq.get('codigo'), dependencias=arq.get('dependencias')).items() if v}
    base = ruta_modelos(raiz, spec['carpeta'], 'carpeta') if spec.get('carpeta') else None
    familias = {f: list(ms) for f, ms in (spec.get('familias') or {}).items()}
    nombres = list(spec['miembros']) if spec.get('miembros') else [m for ms in familias.values() for m in ms]
    if not familias: familias = {m: [m] for m in nombres}
    miembros = []
    for n in nombres:
        ms = dict((spec.get('miembros') or {}).get(n) or {})
        sp = {**defecto, **{k: v for k, v in ms.items() if k not in ('artefactos', 'carpeta')}}
        if Path(n).name != n or n in ('.', '..'): raise RutaNoAutorizada(f'Nombre de miembro no permitido: {n!r}.')
        carpeta = ruta_modelos(raiz, ms['carpeta'], f'miembro {n}') if ms.get('carpeta') else (base / n if base is not None else None)
        if carpeta is None: raise ValueError(f'Miembro {n}: sin carpeta (ni «carpeta» del modelo ni del miembro).')
        if not dentro(Path(raiz) / DIR_MODELOS, carpeta): raise RutaNoAutorizada(f'Miembro {n}: carpeta fuera de {DIR_MODELOS}/.')
        miembros.append(Miembro(n, carpeta, sp, dict(ms.get('artefactos') or {})))
    return miembros, familias


@dataclass
class Informe:
    id: str
    errores: list = field(default_factory=list)
    avisos: list = field(default_factory=list)
    comprobaciones: dict = field(default_factory=dict)

    @property
    def ok(self): return not self.errores

    def error(self, codigo, msg): self.errores.append(dict(codigo=codigo, mensaje=msg))

    def aviso(self, codigo, msg): self.avisos.append(dict(codigo=codigo, mensaje=msg))

    def como_dict(self): return dict(id=self.id, ok=self.ok, errores=self.errores, avisos=self.avisos, comprobaciones=self.comprobaciones)


def _comparar_contrato(inf, spec):
    for lado in ('entrada', 'salida'):
        dec = spec.get(lado)
        if dec is None:
            inf.aviso(f'{lado}_no_declarada', f'Sin «{lado}» en el manifiesto: se asume el contrato del servicio.'); continue
        esp = CONTRATO[lado]
        for k in ('forma', 'variables', 'unidades', 'orientacion', 'tiempo'):
            if k in dec and dec[k] != esp[k]:
                inf.error(f'{lado}_{k}', f'{lado}.{k} = {dec[k]!r}; el servicio exige {esp[k]!r}.')
            elif k not in dec:
                inf.error(f'{lado}_{k}', f'{lado}.{k} no declarado.')
    inf.comprobaciones['contrato_io'] = not any(e['codigo'].startswith(('entrada_', 'salida_')) for e in inf.errores)


def _contexto(inf, spec):
    c = spec.get('contexto_temporal')
    if c is None:
        inf.aviso('contexto_no_declarado', 'Sin «contexto_temporal»: se asume el del servicio.'); return
    exceso = [k for k, v in CONTEXTO_SERVICIO.items() if not isinstance(c.get(k), int) or c[k] > v]
    if exceso:
        inf.error('contexto_temporal', f'El modelo pide más contexto (o no lo declara) en {exceso} del que garantiza el servicio '
                                       f'{CONTEXTO_SERVICIO}: habría que ampliar los márgenes de descarga antes de activarlo.')
    inf.comprobaciones['contexto_temporal'] = not exceso


def validar(id, spec, raiz=ROOT, data_dir=None, hashes=True):
    """Validación estática previa a la activación: no importa torch ni carga pesos (solo lee json/npz sin pickle)."""
    from . import adaptadores as A, combinacion as K
    if spec.get('clase') == 'motor_init53':                # INIT53: el motor de la entrega valida sus 214 miembros
        from .inference import instanciar
        return instanciar(id, spec, raiz, data_dir=data_dir).validar(hashes)
    inf = Informe(id)
    if spec.get('plantilla') or spec.get('estado') == 'plantilla':
        inf.error('plantilla', 'Es una PLANTILLA de manifiesto: no describe artefactos reales y no se puede activar.')
    if spec.get('version_manifiesto') != VERSION_ESQUEMA:
        inf.aviso('esquema_antiguo', f'Entrada sin version_manifiesto={VERSION_ESQUEMA}: se usan valores por defecto.')
    if spec.get('estado') is not None and spec['estado'] not in ESTADOS: inf.error('estado', f'estado desconocido {spec["estado"]!r}.')
    try: miembros, familias = resolver(spec, raiz)
    except RutaNoAutorizada as e:
        inf.error('ruta_no_autorizada', str(e)); return inf
    except (KeyError, ValueError, TypeError) as e:
        inf.error('miembros', f'No se pudieron resolver los miembros: {e}'); return inf
    if not miembros: inf.error('miembros', 'El modelo no tiene miembros.')
    en_familias = [m for ms in familias.values() for m in ms]
    if sorted(en_familias) != sorted(m.nombre for m in miembros):
        inf.error('familias', 'Las familias deben contener exactamente a los miembros, una vez cada uno.')
    _comparar_contrato(inf, spec); _contexto(inf, spec)

    # static.npz (lo usan todos los adaptadores) y su huella declarada
    st = Path(data_dir) / 'static.npz' if data_dir else Path(raiz) / 'data' / 'static.npz'
    dec = (spec.get('datos_estaticos') or {}).get('sha256')
    if not st.is_file(): inf.error('static_ausente', f'Falta {st.name}.')
    elif hashes and dec and sha256_archivo(st) != dec: inf.error('static_hash', 'static.npz no coincide con el sha256 declarado.')
    elif not dec: inf.aviso('static_sin_hash', 'static.npz sin sha256 declarado.')

    disponibles, deps_faltan, cfg_mal, hash_mal, sin_hash = [], set(), [], [], []
    codigo = {}
    for m in miembros:
        try: ad = A.crear(m.nombre, m.carpeta, m.spec)
        except A.ErrorAdaptador as e: inf.error('adaptador', str(e)); continue
        if ad.estado != 'implementado_probado':
            inf.aviso('adaptador_no_probado', f'{m.nombre}: el adaptador {ad.nombre} es una interfaz preparada, sin validación con pesos reales.')
        deps_faltan.update(ad.faltan_dependencias())
        try: [ruta_codigo(raiz, r, m.nombre) for r in ad.codigo]
        except RutaNoAutorizada as e: inf.error('ruta_no_autorizada', str(e)); continue
        for r, h in A.hash_codigo(ad.codigo, raiz).items():
            codigo[r] = h
            if h is None: inf.error('codigo_ausente', f'{m.nombre}: falta el código de inferencia {r}.')
        if ad.cargador:
            # el módulo que se importa debe ser EXACTAMENTE un archivo de `codigo` de la raíz (el que entra en la huella)
            archivo = ad.modulo().replace('.', '/') + '.py'
            origen = A.origen_modulo(ad.modulo())
            if archivo not in ad.codigo:
                inf.error('cargador_no_declarado', f'{m.nombre}: el cargador {ad.cargador} no está en «codigo» ({archivo}).')
            elif origen is not None and Path(origen).resolve() != (Path(raiz) / archivo).resolve():
                inf.error('cargador_otro_origen', f'{m.nombre}: {ad.modulo()} se importaría desde otro archivo que el declarado.')
        if ad.usa_pickle and not m.spec.get('permitir_pickle'):
            inf.error('pickle_no_autorizado', f'{m.nombre}: el adaptador {ad.nombre} deserializa pickle/joblib (puede ejecutar código); '
                                              'requiere «permitir_pickle: true» explícito en el miembro, procedencia confiable y sha256.')
        faltan = ad.faltan_artefactos()
        if faltan: inf.error('artefactos_ausentes', f'{m.nombre}: faltan {", ".join(faltan)} en {m.carpeta}.'); continue
        fuera = [f for f in ad.artefactos if not dentro(Path(raiz) / DIR_MODELOS, m.carpeta / f)]
        if fuera: inf.error('ruta_no_autorizada', f'{m.nombre}: {", ".join(fuera)} apunta fuera de {DIR_MODELOS}/ (enlace simbólico).'); continue
        disponibles.append(m.nombre)
        for f in ad.artefactos:
            d = (m.artefactos.get(f) or {}).get('sha256')
            if not d: sin_hash.append(f'{m.nombre}/{f}'); continue
            if hashes and sha256_archivo(m.carpeta / f) != d: hash_mal.append(f'{m.nombre}/{f}')
        cfg_mal += [f'{m.nombre}: {p}' for p in ad.comprobar_config()]
        if ad.usa_pickle and any(not (m.artefactos.get(f) or {}).get('sha256') for f in ad.artefactos):
            inf.error('pickle_sin_hash', f'{m.nombre}: artefacto pickle/joblib sin sha256 declarado: no se cargará.')
    if deps_faltan: inf.error('dependencias', f'Faltan módulos de Python: {", ".join(sorted(deps_faltan))}.')
    if hash_mal: inf.error('hash', f'sha256 distinto del declarado: {", ".join(hash_mal)}.')
    if sin_hash:
        (inf.error if spec.get('version_manifiesto') == VERSION_ESQUEMA else inf.aviso)(
            'sin_hash', f'Artefactos sin sha256 declarado: {", ".join(sin_hash)}.')
    for p in cfg_mal: inf.error('config', p)

    try: K.crear(spec.get('combinacion'), [m.nombre for m in miembros], familias)
    except K.ErrorCombinacion as e: inf.error('combinacion', str(e))
    inf.comprobaciones.update(miembros_total=len(miembros), miembros_disponibles=len(disponibles),
                              hashes_verificados=hashes and not hash_mal and not sin_hash, dependencias_ok=not deps_faltan,
                              combinacion_ok=not any(e['codigo'] == 'combinacion' for e in inf.errores), codigo=codigo)
    return inf


def huella(spec, raiz=ROOT, data_dir=None):
    """sha256 de todo lo que cambia la predicción (ver docstring del módulo). Lanza FileNotFoundError si falta algo."""
    from . import adaptadores as A, combinacion as K
    if spec.get('clase') == 'motor_init53':
        from .inference import instanciar
        return instanciar('init53', spec, raiz, data_dir=data_dir).huella()
    miembros, familias = resolver(spec, raiz)
    ident = dict(esquema='huella-1', preprocesado=VERSION_PREPROCESADO, contrato=CONTRATO, contexto=CONTEXTO_SERVICIO,
                 static=sha256_archivo((Path(data_dir) if data_dir else Path(raiz) / 'data') / 'static.npz'), miembros={})
    for m in miembros:
        ad = A.crear(m.nombre, m.carpeta, m.spec)
        for r in ad.codigo: ruta_codigo(raiz, r, m.nombre)
        ident['miembros'][m.nombre] = dict(**ad.identidad(), codigo_sha=A.hash_codigo(ad.codigo, raiz),
                                           artefactos={f: sha256_archivo(m.carpeta / f) for f in ad.artefactos})
    ident['combinacion'] = K.crear(spec.get('combinacion'), [m.nombre for m in miembros], familias).identidad()
    return hashlib.sha256(json.dumps(ident, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


DIR_VALIDACIONES = 'models/validaciones'   # informes operativos autorizados del registro de producción


def _informe_operativo(act, raiz):
    """(informe, motivos). Lee y verifica el informe de validación operativa al que apunta la autorización.

    `activacion.informe_operativo = {"archivo": ..., "sha256": ...}`. En el registro de producción, `archivo` es una
    ruta relativa bajo models/ (models/validaciones/<model_version>.json). Una ruta absoluta solo se acepta para
    registros temporales (ensayos): el archivo es un JSON de datos, nunca código. El sha256 fija el informe exacto que
    revisó la persona que autorizó: si el archivo cambia, la autorización deja de valer."""
    ref = act.get('informe_operativo')
    if not isinstance(ref, dict) or not ref.get('archivo') or not ref.get('sha256'):
        return None, ['sin informe de validación operativa vinculado (activacion.informe_operativo = {archivo, sha256})']
    try:
        ruta = Path(ref['archivo']) if Path(ref['archivo']).is_absolute() else ruta_modelos(raiz, ref['archivo'], 'informe_operativo')
        datos = ruta.read_bytes()
    except (RutaNoAutorizada, OSError) as e:
        return None, [f'informe de validación operativa no disponible: {e}']
    if hashlib.sha256(datos).hexdigest() != str(ref['sha256']).lower():
        return None, [f'el informe de validación operativa {ref["archivo"]} no coincide con el sha256 autorizado (fue modificado o es otro)']
    try: inf = json.loads(datos)
    except ValueError as e: return None, [f'informe de validación operativa ilegible: {e}']
    if not isinstance(inf, dict): return None, ['informe de validación operativa con formato inválido']
    return inf, []


def motivos_activacion(spec, version=None, raiz=ROOT):
    """Motivos por los que un modelo NO puede activarse por decisión de registro (lista vacía = autorizado).

    Política obligatoria (fase 6C):
    - No es una plantilla.
    - `activacion.permitida` es exactamente true (si falta, no está autorizado).
    - `activacion.model_version_validada` existe y coincide EXACTAMENTE con la identidad de inferencia actual
      (`version`). Cambiar pesos, estadísticas, configuración, static.npz, código, combinación o preprocesado cambia
      `model_version` y anula la autorización anterior.
    - `activacion.informe_operativo` apunta a un informe de `weather.validar_modelo --inferencia` cuyo sha256 coincide,
      con `tipo = estatica+inferencia`, `ok`, `validacion_operativa` e `inferencia.ok` en true y la misma
      `model_version`. El campo `model_version_validada` por sí solo NO prueba que se ejecutara una inferencia: lo
      prueba (como registro firmado por hash, no criptográficamente) el informe enlazado.
    Con `version=None` se comprueba todo salvo la coincidencia con la identidad actual (se hace tras construir).
    No repite la inferencia: solo lee el informe (unos KB) en cada arranque."""
    motivos = []
    if spec.get('plantilla') or spec.get('estado') == 'plantilla': motivos.append('es una plantilla de manifiesto')
    act = spec.get('activacion') or {}
    if act.get('permitida') is not True:
        motivos.append('sin autorización explícita (activacion.permitida debe ser true; si falta, no está autorizado)')
    vv = act.get('model_version_validada')
    if not vv:
        motivos.append('sin evidencia operativa vinculada (falta activacion.model_version_validada): la validación '
                       'estática no basta; ejecuta weather.validar_modelo --inferencia --salida y autoriza esa model_version')
    elif version and vv != version:
        motivos.append(f'la validación operativa autorizada corresponde a {vv}, pero la identidad actual es {version} '
                       '(cambiaron pesos, código, combinación o preprocesado): hay que volver a validar y autorizar')
    if act.get('permitida') is True and vv:
        inf, m = _informe_operativo(act, raiz); motivos += m
        if inf is not None:
            fallos = [k for k, ok in (('tipo = estatica+inferencia', inf.get('tipo') == 'estatica+inferencia'),
                                      ('ok', inf.get('ok') is True), ('validacion_operativa', inf.get('validacion_operativa') is True),
                                      ('inferencia.ok', (inf.get('inferencia') or {}).get('ok') is True)) if not ok]
            if fallos: motivos.append(f'el informe enlazado no acredita una validación operativa exitosa ({", ".join(fallos)})')
            if inf.get('model_version') != vv:
                motivos.append(f'el informe enlazado corresponde a {inf.get("model_version")}, no a la model_version_validada {vv}')
            elif not fallos and (inf.get('inferencia') or {}).get('version') != vv:
                motivos.append(f'la inferencia del informe enlazado se ejecutó con otra identidad '
                               f'({(inf.get("inferencia") or {}).get("version")}), no con {vv}')
    return motivos


def huella_pesos_legada(miembros):
    """Algoritmo de `model_version` de las fases 1–5 (solo model.pt/stats.npz/args.json): se conserva como
    `weights_fingerprint` para trazabilidad con la caché y los documentos anteriores (r13-2a08b3eb4286)."""
    h = hashlib.sha256()
    for m in sorted(miembros, key=lambda x: x.nombre):
        for f in ('model.pt', 'stats.npz', 'args.json'):
            h.update(f'{m.nombre}/{f}:{sha256_archivo(m.carpeta / f)}'.encode())
    return h.hexdigest()[:12]
