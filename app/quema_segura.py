"""QuemaSegura · GFS 27 km -> ensamble de 5 familias a 3 km -> riesgo de incendio y ventanas de quema -> app web móvil.

  python app/quema_segura.py                       # sirve la app en http://<ip-local>:8000 (abrir en el celular, misma wifi)
  python app/quema_segura.py --salidas 2024-07-15  # solo las salidas: resumen en pantalla + app/salidas/<fecha>.json
  python app/quema_segura.py --salidas vivo        # igual, con el GFS actual de Open-Meteo
  python app/quema_segura.py --calibrar            # terciles de confianza con julio 2024 (para riesgo.CONFIG)

Usa los pesos versionados en models/senderismo/ (registro models/registry.json) y data/static.npz. El GFS y la predicción
vienen del servicio compartido app/weather (la misma descarga e inferencia que Senda).
"""
import json
import os
import platform
import re
import socket
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent; ROOT = APP.parent
sys.path[:0] = [str(ROOT), str(APP)]
import riesgo as R                      # noqa: E402
from weather import estatico, servicio  # noqa: E402

# promedio simple de 5 familias; la U-Net entra como el promedio de sus 3 semillas (fuente única: models/registry.json)
_REGISTRO = json.loads((ROOT / 'models' / 'registry.json').read_text())
FAMILIAS = _REGISTRO['modelos']['r13']['familias']
# ponytail: coordenadas APROXIMADAS (centro poblado), verificar en campo/INEI. Las de fuera del dominio se descartan.
LOCALIDADES = [
    ('Huaraz', -9.527, -77.528, 'Callejón de Huaylas'), ('Caraz', -9.048, -77.810, 'Callejón de Huaylas'),
    ('Yungay', -9.139, -77.745, 'Callejón de Huaylas'), ('Carhuaz', -9.282, -77.646, 'Callejón de Huaylas'),
    ('Recuay', -9.722, -77.456, 'Callejón de Huaylas'), ('Chiquián', -10.152, -77.158, 'Bolognesi'),
    ('Pira', -9.583, -77.708, 'Cordillera Negra'), ('Pariacoto', -9.558, -77.888, 'Cordillera Negra'),
    ('Pamparomás', -9.074, -77.983, 'Cordillera Negra'), ('Huata', -9.017, -77.867, 'Cordillera Negra'),
]
HORIZONTE, MARGEN = 72, 12          # horas a mostrar; contexto extra para el modelo y la mirada de 6 h hacia adelante
FECHA_DEMO = '2024-07-15'
KAGGLE = dict(lb_publico=0.50752, modelo_unico=0.49606, cv_f0=0.4954, unet_3_semillas_f0=0.4907)
LIMA = pd.Timedelta(hours=-5)
FUENTES = dict(vivo='GFS actual de Open-Meteo (gfs_global)', historico='GFS oficial de la competencia (data/test.npz)',
               archivo='GFS histórico de Open-Meteo')


class _Estatico(Mapping):
    """data/static.npz cargado recién al usarlo (antes se cargaba al importar el módulo)."""
    def __getitem__(self, k): return estatico()[k]
    def __iter__(self): return iter(estatico())
    def __len__(self): return len(estatico())


ST = _Estatico()


@lru_cache(maxsize=2)
def redes(pesos=None):
    """Redes del ensamble ya cargadas. Por defecto, las del servicio compartido (models/senderismo/ versionado)."""
    if pesos is None: return servicio().modelo.cargar()
    return _modelo_en(pesos).cargar()


@lru_cache(maxsize=2)
def _modelo_en(pesos):
    from weather.inference import EnsambleFamilias
    return EnsambleFamilias('r13', dict(_REGISTRO['modelos']['r13'], carpeta=str(Path(pesos).resolve())))


def ensamble(X, t, *, pesos=None):
    """GFS (n,17,13,4) -> media y desviación de las 5 familias (n,70,35,4), y segundos de inferencia (sin la carga)."""
    p = (servicio().modelo if pesos is None else _modelo_en(pesos)).predecir(X, t)
    return p.media, p.desv, p.segundos


def _rango_historico(fecha):
    d0, d1 = pd.Timestamp(fecha) - pd.Timedelta(days=1), pd.Timestamp(fecha) + pd.Timedelta(days=3, hours=23)
    return d0, d1


def gfs_historico(fecha):
    """GFS de [fecha−1, fecha+3] UTC: data oficial (test.npz, julio 2024) si cubre el rango; si no, Open-Meteo histórico."""
    d0, d1 = _rango_historico(fecha)
    srv = servicio()
    try:
        d = srv.datos_oficiales(); tt = pd.to_datetime(d.t, format='%Y%m%d%H'); m = (tt >= d0) & (tt <= d1)
        if m.sum() == 5 * 24: return d.X[m], d.t[m], FUENTES['historico']
    except FileNotFoundError:
        pass
    d = srv.datos_archivo(d0.strftime('%Y-%m-%d'), d1.strftime('%Y-%m-%d'))
    return d.X, d.t, FUENTES['archivo']


def gfs_vivo():
    """La misma descarga GFS compartida que Senda, con la configuración de Open-Meteo que reproduce el GFS oficial."""
    d = servicio().datos_vivo(horas=HORIZONTE + R.CONFIG['fut_h'])
    return d.X, d.t, FUENTES['vivo'], d.aviso


def salidas(modo='historico', fecha=FECHA_DEMO, _hora=None):
    """Todo lo que muestra la app, como dict serializable. _hora solo entra en la clave del cache (modo vivo)."""
    srv, n_total = servicio(), HORIZONTE + R.CONFIG['fut_h']
    if modo == 'vivo':
        inicio = pd.Timestamp.now(tz='UTC').floor('h').to_pydatetime()
        b, idx = srv.ventana('vivo', inicio, n_total)
    else:
        inicio = (pd.Timestamp(fecha) - LIMA).tz_localize('UTC').to_pydatetime()     # 00 h de Lima = 05 UTC
        d0, d1 = _rango_historico(fecha)
        oficial = False
        try:
            tt = pd.to_datetime(srv.datos_oficiales().t, format='%Y%m%d%H')
            oficial = ((tt >= d0) & (tt <= d1)).sum() == 5 * 24
        except FileNotFoundError:
            pass
        if oficial: b, idx = srv.ventana('historico', inicio, n_total)
        else: b, idx = srv.ventana('archivo', inicio, n_total, desde=d0.strftime('%Y-%m-%d'), hasta=d1.strftime('%Y-%m-%d'))
    fuente, aviso, t, seg = FUENTES[b.modo], b.aviso, b.t, b.inferencia_s
    utc = pd.to_datetime(t[idx], format='%Y%m%d%H')

    P, S, lima = b.ia[idx], b.desv[idx], utc + LIMA
    D = R.derivados(P)
    f27 = R.derivados(b.gfs_3km(idx))['ffwi']               # mismo índice desde el GFS crudo interpolado a 3 km

    n, hora = HORIZONTE, lima.hour.values
    fechas = sorted(set(lima[:n].strftime('%Y-%m-%d')))
    sem_es = ('lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo')
    etiquetas = ['Hoy', 'Mañana', 'Pasado mañana'] + [sem_es[pd.Timestamp(f).weekday()].capitalize() for f in fechas[3:]]
    locs = []
    for nombre, la, lo, zona in LOCALIDADES:
        if R.celda(la, lo, ST['wrf_lats'], ST['wrf_lons']) is None: continue
        i, j, win = ventana3(la, lo)
        s = {k: D[k][win].mean((1, 2)) for k in ('viento', 'rh', 't', 'ffwi', 'hdw', 'rocio')}
        u, v = P[..., 2][win].mean((1, 2)), P[..., 3][win].mean((1, 2))
        c = R.confianza(R.desacuerdo(S[win]).mean((1, 2)))
        est, mot = R.estados(s['viento'], s['rh'], s['t'], s['ffwi'], hora, c == 2)
        dias = []
        for k, f in enumerate(fechas):
            idx = np.where(lima[:n].strftime('%Y-%m-%d') == f)[0]
            r = R.resumen_dia(hora[idx].tolist(), est[idx].tolist(), [mot[q] for q in idx])
            dias.append(dict(r, fecha=f, etiqueta=etiquetas[k], ffwi_max=round(float(s['ffwi'][idx].max()), 1),
                             confianza=int(np.bincount(c[idx], minlength=3).argmax())))
        r1 = lambda a: [round(float(x), 1) for x in a[:n]]
        locs.append(dict(nombre=nombre, zona=zona, lat=la, lon=lo, celda=[i, j], altura=int(ST['dem'][i, j]),
                         estado=est[:n].tolist(), motivo=mot[:n], confianza=c[:n].tolist(), viento=r1(s['viento']),
                         dir=r1((np.degrees(np.arctan2(-u, -v)) + 360) % 360), rh=r1(s['rh']), t=r1(s['t']), rocio=r1(s['rocio']),
                         ffwi=r1(s['ffwi']), hdw=r1(s['hdw']), dias=dias,
                         tendencia=R.flecha([d['ffwi_max'] for d in dias[:3]])))
    return dict(
        meta=dict(modo=modo, fecha=fecha if modo != 'vivo' else lima[0].strftime('%Y-%m-%d'), fuente=fuente, aviso=aviso,
                  gfs_utc=[t[0], t[-1]], generado=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  inferencia=dict(segundos=round(seg, 2), horas=len(t), redes=sum(map(len, FAMILIAS.values())),
                                  cpu=f'{platform.machine()} · {os.cpu_count()} hilos', seg_24h=round(seg * 24 / len(t), 2)),
                  familias=list(FAMILIAS), kaggle=KAGGLE, config=R.CONFIG, estados=R.ESTADOS, confianza=R.CONFIANZA,
                  motivos=R.MOTIVOS),
        horas=lima[:n].strftime('%Y-%m-%dT%H').tolist(), localidades=locs,
        mapa=dict(filas=70, cols=35, lat=[float(ST['wrf_lats'][0]), float(ST['wrf_lats'][-1])],
                  lon=[float(ST['wrf_lons'][0]), float(ST['wrf_lons'][-1])], dem=ST['dem'].round().astype(int).ravel().tolist(),
                  ffwi_3km=D['ffwi'][:n].round().astype(int).reshape(n, -1).tolist(),
                  ffwi_27km=f27[:n].round().astype(int).reshape(n, -1).tolist()))


@lru_cache(maxsize=8)
def salidas_json(modo, fecha, hora):   # ponytail: cache en memoria por (modo, fecha, hora UTC); el GFS ya tiene su cache de 3 h
    return json.dumps(salidas(modo, fecha, hora), ensure_ascii=False).encode()


class App(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=str(APP / 'web'), **k)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path != '/api/salidas': return super().do_GET()
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        modo, fecha = q.get('modo', 'historico'), q.get('fecha', FECHA_DEMO)
        try:
            if modo not in ('vivo', 'historico') or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', fecha): raise ValueError('modo o fecha inválidos')
            if modo == 'historico' and pd.Timestamp(fecha) > pd.Timestamp.now() - pd.Timedelta(days=4):
                raise ValueError('Para fechas recientes o futuras usa el modo en vivo.')
            body, code = salidas_json(modo, fecha if modo == 'historico' else '', pd.Timestamp.now(tz='UTC').strftime('%Y%m%d%H')), 200
        except Exception as e:
            body, code = json.dumps({'error': str(e)}, ensure_ascii=False).encode(), 500
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)


def ventana3(la, lo):
    i, j = R.celda(la, lo, ST['wrf_lats'], ST['wrf_lons'])
    return i, j, (slice(None), slice(max(i - 1, 0), i + 2), slice(max(j - 1, 0), j + 2))   # 3×3 celdas


def calibrar():
    """Terciles del desacuerdo normalizado (3×3 en cada localidad, lo mismo que se clasifica), julio 2024:
    régimen fuera del entrenamiento feb–jun."""
    d = np.load(ROOT / 'data' / 'test.npz'); m = np.char.startswith(d['times'].astype(str), '202407')
    _, S, seg = ensamble(d['X'][m], d['times'][m])
    q = np.percentile([R.desacuerdo(S[ventana3(la, lo)[2]]).mean((1, 2)) for _, la, lo, _ in LOCALIDADES], [100 / 3, 200 / 3])
    print(f'{m.sum()} h en {seg:.1f} s · conf_terciles=({q[0]:.4f}, {q[1]:.4f})')


def imprimir(o):
    m = o['meta']; print(f"{m['fuente']} · {m['fecha']} · inferencia {m['inferencia']}")
    if m['aviso']: print('AVISO:', m['aviso'])
    for L in o['localidades']:
        print(f"\n{L['nombre']} ({L['zona']}, {L['altura']} m) tendencia {L['tendencia']}")
        for d in L['dias']: print(f"  {d['etiqueta']:<14} {str(d['semaforo']):<9} FFWI máx {d['ffwi_max']:>5}  conf {R.CONFIANZA[d['confianza']]:<5} {d['texto']}")


if __name__ == '__main__':
    if '--calibrar' in sys.argv: calibrar()
    elif '--salidas' in sys.argv:
        arg = sys.argv[sys.argv.index('--salidas') + 1] if len(sys.argv) > sys.argv.index('--salidas') + 1 else FECHA_DEMO
        o = salidas('vivo', '') if arg == 'vivo' else salidas('historico', arg)
        (APP / 'salidas').mkdir(exist_ok=True); out = APP / 'salidas' / f"quema_segura_{o['meta']['fecha']}.json"
        out.write_text(json.dumps(o, ensure_ascii=False)); imprimir(o); print('\n->', out.relative_to(ROOT))
    else:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try: s.connect(('10.255.255.255', 1)); ip = s.getsockname()[0]
        except OSError: ip = '127.0.0.1'
        port = int(os.environ.get('PORT', 8000))
        print(f'QuemaSegura en http://localhost:{port}  ·  en el celular (misma wifi): http://{ip}:{port}')
        ThreadingHTTPServer(('0.0.0.0', port), App).serve_forever()
