"""Regenera la referencia (golden) de la fase 1 ejecutando el código ANTERIOR al refactor, sin guardarlo en git.

  python app/tests/weather/generar_golden.py [--commit b920eae] [--salida ~/.andesguard-golden/fase1]

Extrae el commit base con `git archive` (solo lectura) en un directorio temporal, enlaza data/ y corre
senderismo.route_forecast(ruta, 'historico') y quema_segura.salidas('historico', '2024-07-15') de esa versión.
QuemaSegura usa los pesos versionados de models/senderismo/ (en el commit base buscaba train/runs/, ausente del repo).
Luego compara sha256 contra referencia_fase1.json. No publica datos oficiales: todo queda en la máquina que lo ejecuta.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REF = Path(__file__).resolve().parent / 'referencia_fase1.json'
RUTAS = ['laguna69', 'churup', 'churup-mirador', 'paron', 'wilcacocha', 'wilcacocha-camino', 'pastoruri']


def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ejecutar_base(base, salida):
    codigo = f'''
import json, sys
sys.path[:0] = [{str(base)!r}, {str(base / 'app')!r}]
import senderismo as S, quema_segura as Q
out = {str(salida)!r}
for rid in {RUTAS!r}:
    json.dump(S.route_forecast(rid, 'historico'), open(f'{{out}}/pronostico_{{rid}}_historico.json', 'w'), ensure_ascii=False)
orig = Q.ensamble
Q.ensamble = lambda X, t, pesos=None: orig(X, t, pesos=S.WEIGHTS)
json.dump(Q.salidas('historico', '2024-07-15'), open(f'{{out}}/quema_salidas_2024-07-15.json', 'w'), ensure_ascii=False)
'''
    subprocess.run([sys.executable, '-c', codigo], check=True, cwd=salida)


def huellas_numericas(carpeta):
    """sha256 de los campos numéricos (sin metadatos de tiempo), estables entre ejecuciones."""
    out = {}
    for rid in RUTAS:
        r = json.loads((carpeta / f'pronostico_{rid}_historico.json').read_text(encoding='utf-8'))
        out[f'pronostico_{rid}'] = hashlib.sha256(json.dumps([r['puntos'], r['ia'], r['gfs']]).encode()).hexdigest()
    q = json.loads((carpeta / 'quema_salidas_2024-07-15.json').read_text(encoding='utf-8'))
    out['quema_2024-07-15'] = hashlib.sha256(json.dumps([q['horas'], q['localidades'], q['mapa']], ensure_ascii=False).encode()).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--commit', default='b920eae')
    ap.add_argument('--salida', default=str(Path.home() / '.andesguard-golden' / 'fase1'))
    a = ap.parse_args()
    salida = Path(a.salida).expanduser(); salida.mkdir(parents=True, exist_ok=True)
    for f in ('static.npz', 'test.npz'):
        if not (ROOT / 'data' / f).is_file(): sys.exit(f'Falta data/{f} (descárgalo por archivo desde Kaggle).')
    with tempfile.TemporaryDirectory(prefix='golden-base-') as tmp:
        tar = Path(tmp) / 'base.tar'
        subprocess.run(['git', '-C', str(ROOT), 'archive', '-o', str(tar), a.commit, 'app', 'models', 'modelo.py',
                        'modelo_r6.py', 'modelo_r7.py', 'modelo_r8.py', 'modelo_r9.py', 'modelo_r12.py'], check=True)
        base = Path(tmp) / 'base'; base.mkdir()
        with tarfile.open(tar) as t: t.extractall(base, filter='data')
        os.symlink(ROOT / 'data', base / 'data')
        ejecutar_base(base, salida)
    h = huellas_numericas(salida)
    if REF.is_file():
        esperado = json.loads(REF.read_text(encoding='utf-8'))['golden_sha256_numerico']
        malos = [k for k in esperado if esperado[k] != h.get(k)]
        print('Golden idéntico a la fase 1.' if not malos else f'Golden DISTINTO en: {malos}')
        sys.exit(1 if malos else 0)
    print(json.dumps(h, indent=1))


if __name__ == '__main__':
    main()
