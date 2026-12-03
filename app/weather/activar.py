"""Activación y recuperación del modelo meteorológico (con reinicio del servicio; no hay cambio en caliente).

  cd app
  python -m weather.activar --estado            # activo, anterior y si cada modelo es activable
  python -m weather.activar candidato           # valida y marca «candidato» como activo (guarda el anterior)
  python -m weather.activar --revertir          # vuelve al modelo anterior (también validado)

Reglas:
  - Solo se activa un modelo registrado, que no sea plantilla, con activacion.permitida = true (decisión humana
    tras revisar el informe de weather.validar_modelo) y que supere la validación estática en este momento.
  - Si algo falla, el registro no se toca y el comando termina con código 1 y el motivo.
  - Tras activar o revertir hay que reiniciar el servicio (app/senderismo.py). ANDESGUARD_MODEL, si está definida,
    tiene prioridad sobre «activo» (útil para probar sin tocar el registro: ANDESGUARD_MODEL=r13).
  - Las cachés de otros modelos no se mezclan: la clave incluye model_version y el mantenimiento borra las de
    versiones que ya no están activas.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .config import ROOT, config
from . import manifiesto as M


class ErrorActivacion(RuntimeError):
    pass


def activable(reg, id, raiz=ROOT, data_dir=None):
    """(ok, motivos) sin cargar pesos."""
    if id not in reg['modelos']: return False, [f'{id!r} no está en el registro.']
    try: spec = M.cargar_spec(reg['modelos'][id], raiz)
    except (OSError, ValueError) as e: return False, [f'manifiesto ilegible o no autorizado: {e}']
    motivos = []
    if spec.get('plantilla') or spec.get('estado') == 'plantilla': motivos.append('es una plantilla')
    if not (spec.get('activacion') or {}).get('permitida', True): motivos.append('activacion.permitida = false')
    inf = M.validar(id, spec, raiz, data_dir or config().data_dir)
    motivos += [e['mensaje'] for e in inf.errores]
    return not motivos, motivos


def _guardar(ruta, reg):
    ruta = Path(ruta)
    """Escritura atómica: archivo temporal en la misma carpeta, fsync y os.replace. Si algo falla, el registro
    anterior queda intacto y el temporal se borra."""
    fd, tmp = tempfile.mkstemp(dir=ruta.parent, prefix='.registry-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(json.dumps(reg, indent=1, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, ruta)
    except BaseException:
        try: os.unlink(tmp)
        except FileNotFoundError: pass
        raise


def activar(id, registro=None, raiz=ROOT, data_dir=None):
    ruta = Path(registro or config().registry); reg = M.leer_registro(ruta)
    ok, motivos = activable(reg, id, raiz, data_dir)
    if not ok: raise ErrorActivacion(f'No se activa {id!r}: ' + '; '.join(motivos))
    if reg.get('activo') == id: return reg
    reg['anterior'], reg['activo'] = reg.get('activo'), id
    _guardar(ruta, reg); return reg


def revertir(registro=None, raiz=ROOT, data_dir=None):
    ruta = Path(registro or config().registry); reg = M.leer_registro(ruta)
    previo = reg.get('anterior')
    if not previo: raise ErrorActivacion('No hay modelo anterior registrado al que volver.')
    ok, motivos = activable(reg, previo, raiz, data_dir)
    if not ok: raise ErrorActivacion(f'No se puede volver a {previo!r}: ' + '; '.join(motivos))
    reg['anterior'], reg['activo'] = reg.get('activo'), previo
    _guardar(ruta, reg); return reg


def estado(registro=None, raiz=ROOT, data_dir=None):
    reg = M.leer_registro(registro or config().registry)
    modelos = {}
    for i in reg['modelos']:
        ok, motivos = activable(reg, i, raiz, data_dir)
        modelos[i] = dict(activable=ok, motivos=motivos)
    return dict(activo=reg.get('activo'), anterior=reg.get('anterior'), ANDESGUARD_MODEL=config().modelo or None,
                ANDESGUARD_MODEL_FALLBACK=config().modelo_respaldo or None, modelos=modelos)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('id', nargs='?'); ap.add_argument('--revertir', action='store_true')
    ap.add_argument('--estado', action='store_true'); ap.add_argument('--registro', default=None)
    a = ap.parse_args(argv)
    try:
        if a.revertir: r = revertir(a.registro)
        elif a.id: r = activar(a.id, a.registro)
        else: print(json.dumps(estado(a.registro), indent=2, ensure_ascii=False)); return 0
    except (ErrorActivacion, OSError, ValueError) as e:
        print(f'ERROR: {e}', file=sys.stderr); return 1
    print(f"Activo: {r['activo']} (anterior: {r['anterior']}). Reinicia el servicio para aplicarlo.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
