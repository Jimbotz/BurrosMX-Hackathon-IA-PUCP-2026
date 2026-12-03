"""Validación previa a la activación de un modelo meteorológico.

  cd app
  python -m weather.validar_modelo                       # todos los modelos del registro, modo estático
  python -m weather.validar_modelo r13                   # uno, modo estático (no carga pesos ni importa torch)
  python -m weather.validar_modelo --manifiesto ruta.json --id candidato     # manifiesto aún no registrado
  python -m weather.validar_modelo r13 --inferencia      # + carga y prueba de inferencia con data/test.npz
  python -m weather.validar_modelo r13 --inferencia --salida informe.json

Modo estático: artefactos presentes, sha256, adaptador y su código, dependencias, contrato de entrada/salida
(forma, orden de variables, unidades, orientación, tiempo UTC), estadísticas de normalización, contexto temporal,
coherencia del plan de combinación y disponibilidad de miembros.

Modo inferencia (solo si el estático pasa con TODOS los sha256 declarados y verificados: no se ejecutan
checkpoints de procedencia desconocida): tiempo de carga, tiempo de inferencia, memoria (RSS máximo del proceso),
forma de salida, valores no finitos y compatibilidad de unidades (rangos físicos). Usa el GFS oficial de
data/test.npz SOLO como entrada de prueba: test.npz no tiene etiquetas y esto NO es evidencia de precisión.

El informe lleva `model_version` (identidad exacta) y `validacion_operativa` (true solo si la inferencia pasó con esa
identidad). La autorización del registro debe enlazarlo: activacion.model_version_validada + activacion.informe_operativo
{archivo, sha256} (ver docs/MODEL_INTEGRATION.md, sección 13.6). La validación estática sola nunca autoriza.

Código de salida: 0 si todo pasa, 1 si hay errores.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .config import ROOT, config
from . import manifiesto as M

# Rangos físicos de la SALIDA para detectar unidades equivocadas (°C en vez de K, fracción en vez de %, etc.).
RANGOS_SALIDA = dict(RH=(0.0, 100.0), T=(200.0, 330.0), U=(-60.0, 60.0), V=(-60.0, 60.0))


try:
    import resource
except ImportError:          # Windows no tiene getrusage: la memoria queda como null en el informe
    resource = None


def _rss_mb(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1) if resource else None


def ventana_oficial(data_dir, horas):
    """Primer tramo de `horas` horas de test.npz con contexto completo (más el contexto necesario)."""
    from .inference import contexto_completo
    z = np.load(Path(data_dir) / 'test.npz', allow_pickle=False)
    X, t = z['X'], z['times'].astype(str)
    ok = np.flatnonzero(contexto_completo(t))
    if not len(ok): raise RuntimeError('test.npz no tiene horas con contexto completo.')
    i0 = max(0, ok[0] - M.CONTEXTO_SERVICIO['pasado_h'] - M.CONTEXTO_SERVICIO['init_h'] - 12)
    sl = slice(i0, min(len(t), ok[0] + horas + M.CONTEXTO_SERVICIO['futuro_h']))
    return X[sl], t[sl]


def prueba_inferencia(id, spec, raiz, data_dir, horas=48):
    from .inference import EnsambleFamilias
    r = dict(advertencia='Prueba técnica con el GFS oficial de test.npz (sin etiquetas): no mide precisión.')
    m = EnsambleFamilias(id, spec, raiz=raiz, data_dir=data_dir)
    r['rss_inicio_mb'] = _rss_mb()
    t0 = time.time(); m.cargar(); r['carga_s'] = round(time.time() - t0, 2); r['rss_tras_carga_mb'] = _rss_mb()
    X, t = ventana_oficial(data_dir, horas)
    r['entrada'] = dict(desde=str(t[0]), hasta=str(t[-1]), horas=len(t))
    try:
        p = m.predecir(X, t)
    except RuntimeError as e:                    # validar_salida: forma o no finitos
        r.update(ok=False, error=str(e)); return r
    r['inferencia_s'] = round(p.segundos, 2); r['s_por_24h'] = round(p.segundos / len(t) * 24, 2)
    r['rss_max_mb'] = _rss_mb()
    r['forma_salida'] = list(p.media.shape); r['no_finitos'] = int((~np.isfinite(p.media)).sum())
    rangos, fuera = {}, []
    for v, (lo, hi) in RANGOS_SALIDA.items():
        x = p.media[..., M.CONTRATO['salida']['variables'].index(v)]
        rangos[v] = [round(float(x.min()), 3), round(float(x.max()), 3)]
        if x.min() < lo or x.max() > hi: fuera.append(v)
    r['rangos_salida'] = rangos; r['unidades_compatibles'] = not fuera
    r['desv_media'] = [round(float(p.desv[..., k].mean()), 4) for k in range(4)]
    r['version'] = m.version
    r['ok'] = r['no_finitos'] == 0 and not fuera and r['forma_salida'] == [len(t), 70, 35, 4]
    if fuera: r['error'] = f'Salida fuera de rangos físicos en {fuera} (¿unidades u orientación?).'
    return r


def validar_uno(id, spec, raiz=ROOT, data_dir=None, inferencia=False, horas=48):
    data_dir = data_dir or config().data_dir
    import time as _t
    t0 = _t.time(); inf = M.validar(id, spec, raiz, data_dir)
    out = inf.como_dict(); out['estatica_s'] = round(_t.time() - t0, 3)
    # Identidad exacta a la que se refiere el informe (para activacion.model_version_validada)
    try: out['model_version'] = f'{id}-{M.huella(spec, raiz, data_dir)[:12]}' if inf.ok else None
    except (OSError, ValueError) as e: out['model_version'] = None; out.setdefault('avisos', []).append(dict(codigo='huella', mensaje=str(e)))
    out['tipo'] = 'estatica+inferencia' if inferencia else 'estatica'
    out['generado_utc'] = _t.strftime('%Y-%m-%dT%H:%M:%SZ', _t.gmtime())
    out['validacion_operativa'] = False      # solo True si la prueba de inferencia pasa (abajo); la estática no basta
    if inferencia:
        if not inf.ok:
            out['inferencia'] = dict(ok=False, omitida='La validación estática falló: no se cargan pesos.')
        elif not inf.comprobaciones.get('hashes_verificados'):
            out['inferencia'] = dict(ok=False, omitida='Hay artefactos sin sha256 declarado y verificado: no se ejecutan '
                                                       'checkpoints de procedencia desconocida.')
        elif not (Path(data_dir) / 'test.npz').is_file():
            out['inferencia'] = dict(ok=False, omitida='Falta data/test.npz (GFS oficial) para la prueba.')
        else:
            try: out['inferencia'] = prueba_inferencia(id, spec, raiz, data_dir, horas)
            except Exception as e: out['inferencia'] = dict(ok=False, error=f'{type(e).__name__}: {e}')
        out['ok'] = out['ok'] and out['inferencia'].get('ok', False)
        out['validacion_operativa'] = bool(out['ok'] and out['inferencia'].get('version') == out['model_version'])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('id', nargs='?', help='modelo del registro (por defecto: todos)')
    ap.add_argument('--registro', default=None)
    ap.add_argument('--manifiesto', help='manifiesto JSON no registrado (requiere --id o usa el nombre del archivo)')
    ap.add_argument('--inferencia', action='store_true', help='carga los pesos y prueba la inferencia con test.npz')
    ap.add_argument('--horas', type=int, default=48)
    ap.add_argument('--salida', help='guarda el informe JSON aquí')
    a = ap.parse_args(argv)
    if a.manifiesto:
        spec = json.loads(Path(a.manifiesto).read_text(encoding='utf-8'))
        modelos = {a.id or Path(a.manifiesto).stem: spec}
    else:
        reg = M.leer_registro(a.registro or config().registry)
        ids = [a.id] if a.id else list(reg['modelos'])
        if a.id and a.id not in reg['modelos']: ap.error(f'{a.id!r} no está en el registro.')
        modelos = {i: M.cargar_spec(reg['modelos'][i], ROOT) for i in ids}
    informes = [validar_uno(i, s, inferencia=a.inferencia, horas=a.horas) for i, s in modelos.items()]
    texto = json.dumps(informes if len(informes) > 1 else informes[0], indent=2, ensure_ascii=False)
    if a.salida:
        Path(a.salida).write_text(texto + '\n', encoding='utf-8', newline='\n')   # mismo sha256 en Windows y Linux
        if len(informes) == 1 and informes[0]['validacion_operativa']:
            # Ayuda para la autorización HUMANA (no la aplica): vincula esta identidad con este informe exacto
            import hashlib
            mv = informes[0]['model_version']; destino = f'{M.DIR_VALIDACIONES}/{mv}.json'
            act = dict(permitida=True, model_version_validada=mv,
                       informe_operativo=dict(archivo=destino, sha256=hashlib.sha256(Path(a.salida).read_bytes()).hexdigest()))
            print(f'Validación operativa OK. Para autorizarla (decisión humana), copia {a.salida} SIN MODIFICARLO a '
                  f'{destino} (el sha256 no cambia) y añade al modelo en el registro:\n'
                  + json.dumps(dict(activacion=act), indent=1, ensure_ascii=False), file=sys.stderr)
    print(texto)
    return 0 if all(r['ok'] for r in informes) else 1


if __name__ == '__main__':
    sys.exit(main())
