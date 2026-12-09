"""Activación y recuperación del modelo meteorológico (con reinicio del servicio; no hay cambio en caliente).

  cd app
  python -m weather.activar --estado            # activo, anterior y si cada modelo es activable
  python -m weather.activar candidato           # valida y marca «candidato» como activo (guarda el anterior)
  python -m weather.activar --revertir          # vuelve al modelo anterior (también validado)

Reglas:
  - Solo se activa un modelo registrado, que no sea plantilla, que supere la validación estática en este momento y
    cuya autorización humana sea completa (obligatorio desde la fase 6C):
      activacion.permitida = true (explícito; si falta, no está autorizado),
      activacion.model_version_validada = identidad actual exacta,
      activacion.informe_operativo = {archivo, sha256} de un informe de weather.validar_modelo --inferencia exitoso
      para esa misma model_version.
    El informe deja de valer si cambian pesos, código, estadísticas, combinación o preprocesado (cambia la identidad).
    Las mismas reglas aplican al arrancar el servicio, con ANDESGUARD_MODEL y con ANDESGUARD_MODEL_FALLBACK.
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
    inf = M.validar(id, spec, raiz, data_dir or config().data_dir)
    version = None
    if inf.ok:
        from .inference import instanciar                # identidad actual (hashes; no infiere)
        try: version = instanciar(id, spec, raiz=raiz, data_dir=data_dir).version
        except (ValueError, KeyError, TypeError, OSError) as e: return False, [f'manifiesto inválido: {e}']
    motivos = M.motivos_activacion(spec, version, raiz=raiz) + [e['mensaje'] for e in inf.errores]
    return not motivos, motivos


def _guardar(ruta, reg):
    ruta = Path(ruta)
    """Escritura atómica: archivo temporal en la misma carpeta, fsync y os.replace. Si algo falla, el registro
    anterior queda intacto y el temporal se borra."""
    fd, tmp = tempfile.mkstemp(dir=ruta.parent, prefix='.registry-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(reg, indent=1, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())
        os.chmod(tmp, 0o644)       # mkstemp crea 0600: el servicio (otro usuario, p. ej. en Docker) no podría leerlo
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
        try: act = M.cargar_spec(reg['modelos'][i], raiz).get('activacion') or {}
        except (OSError, ValueError): act = {}
        # La evidencia es obligatoria: «vinculada» solo si el informe enlazado se verificó para la identidad actual
        modelos[i] = dict(activable=ok, motivos=motivos, validacion_operativa_vinculada=ok,
                          model_version_validada=act.get('model_version_validada'),
                          informe_operativo=(act.get('informe_operativo') or {}).get('archivo'))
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
