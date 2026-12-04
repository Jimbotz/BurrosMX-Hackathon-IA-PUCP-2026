"""Ensayo integral de sustitución de modelo (fase 6C): incorporación, validación, activación, reversión y rechazos
con servidores HTTP locales reales.

  python app/tests/weather/ensayo_sustitucion.py --salida /ruta/informe.json   [--puerto 8761] [--conservar]

Qué hace (todo en una carpeta temporal; NUNCA toca models/registry.json ni la caché habitual):
  1. Registro temporal = copia del de producción + el candidato de ENSAYO «ensayo_media_miembros»: los MISMOS 7
     checkpoints del R13 compacto (sin copiarlos: mismas rutas y sha256) combinados con `media_miembros` en vez de
     `media_familias`. No es una arquitectura nueva, ni un modelo entrenado, ni una submission, ni más preciso.
  2. Caché temporal propia (ANDESGUARD_CACHE_DIR) sembrada con una COPIA del GFS vivo ya guardado, si existe.
  3. Servidor `app/senderismo.py` en 127.0.0.1:<puerto> con ANDESGUARD_MODEL_REGISTRY apuntando al registro
     temporal. Solo modo `historico` (GFS oficial de data/test.npz). Un proxy HTTP inexistente bloquea cualquier
     salida accidental a Internet (no se consulta Open-Meteo).
  4. A (R13) -> validar candidato (CLI real) -> autorizar en el registro temporal -> `weather.activar` (CLI real)
     -> reinicio -> B -> `weather.activar --revertir` -> reinicio -> A otra vez; consultas HTTP a los 5 endpoints.
  5. Rechazos (CLI y servidor), selección por ANDESGUARD_MODEL, respaldo explícito y error de carga/inferencia.
     Política de autorización obligatoria: permitida = true + model_version_validada = identidad actual +
     informe_operativo {archivo, sha256} de una validación --inferencia exitosa de esa identidad. El r13 del registro
     temporal hereda la autorización real de producción (models/validaciones/r13-796695d7915f.json); el candidato se
     autoriza con el informe que genera aquí el CLI (ruta absoluta en la carpeta temporal).
  6. Limpieza: detiene servidores y borra solo la carpeta temporal (salvo --conservar).

data/test.npz se usa solo como ENTRADA meteorológica: nada de esto mide precisión.
"""
import argparse
import copy
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / 'app'
PY = sys.executable
REG_PROD = ROOT / 'models' / 'registry.json'
CANDIDATO = 'ensayo_media_miembros'
INICIO = '2024-07-15T05:00:00Z'          # = senderismo.ARCHIVE (15 jul 2024 00:00 Lima): mismo bloque que la ruta
HORA_GRID = '2024-07-15T18:00:00Z'
INICIO_CONC = '2024-07-20T05:00:00Z'      # ventana distinta para la prueba de concurrencia
HUARAZ = dict(id='huaraz', latitude=-9.53, longitude=-77.53)
LIMA = dict(id='lima', latitude=-12.05, longitude=-77.04)
VOLATILES = {'generated_at', 'generado', 'segundos', 'inferencia_s', 'load_s', 'metrics', 'cache', 'uptime_s', 'recent_errors',
             'provider', 'checked_at', 'now', 'server_time', 'live'}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rss_hwm_mb(pid):
    try:
        for ln in Path(f'/proc/{pid}/status').read_text(encoding='utf-8').splitlines():
            if ln.startswith('VmHWM:'): return round(int(ln.split()[1]) / 1024, 1)
    except OSError: return None


class Servidor:
    def __init__(self, puerto, env, log):
        self.puerto, self.env, self.log, self.p = puerto, env, log, None

    def iniciar(self):
        t0 = time.time()
        self.p = subprocess.Popen([PY, str(APP / 'senderismo.py')], cwd=ROOT, env=self.env, stdout=self.log, stderr=subprocess.STDOUT)
        while True:
            if self.p.poll() is not None: raise RuntimeError('El servidor terminó al arrancar.')
            try:
                c, _ = self.pedir('GET', '/api/meteo/status', timeout=5)
                if c == 200: return round(time.time() - t0, 2)
            except OSError: pass
            if time.time() - t0 > 120: raise RuntimeError('El servidor no respondió en 120 s.')
            time.sleep(0.2)

    def pedir(self, metodo, ruta, cuerpo=None, timeout=300):
        c = http.client.HTTPConnection('127.0.0.1', self.puerto, timeout=timeout)
        try:
            datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
            c.request(metodo, ruta, body=datos, headers={'Content-Type': 'application/json'} if datos else {})
            r = c.getresponse(); txt = r.read()
            return r.status, json.loads(txt) if txt else None
        finally:
            c.close()

    def detener(self):
        if self.p and self.p.poll() is None:
            hwm = rss_hwm_mb(self.p.pid)
            self.p.terminate()
            try: self.p.wait(10)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
            return hwm
        return None


def sin_volatiles(o):
    if isinstance(o, dict): return {k: sin_volatiles(v) for k, v in o.items() if k not in VOLATILES}
    if isinstance(o, (list, tuple)): return [sin_volatiles(v) for v in o]
    return o


def hojas_distintas(a, b, ruta='', out=None):
    """Rutas JSON cuyas hojas difieren (hasta 12), para diagnosticar diferencias exactas."""
    out = [] if out is None else out
    if len(out) >= 12: return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)): hojas_distintas(a.get(k), b.get(k), f'{ruta}.{k}', out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)): hojas_distintas(x, y, f'{ruta}[{i}]', out)
    elif a != b: out.append(dict(ruta=ruta, A=a, A2=b))
    return out


def cli(args, env):
    t0 = time.time()
    r = subprocess.run([PY, '-m'] + args, cwd=APP, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr, round(time.time() - t0, 2)


# =============================================================================================================
class Ensayo:
    def __init__(self, puerto, conservar):
        self.tmp = Path(tempfile.mkdtemp(prefix='andesguard-ensayo-6c-'))
        self.reg = self.tmp / 'registry.json'; self.cache = self.tmp / 'cache'; self.cache.mkdir()
        self.puerto, self.conservar = puerto, conservar
        self.log = open(self.tmp / 'servidor.log', 'ab')
        self.inf = dict(carpeta_temporal=str(self.tmp), etapas={}, verificaciones=[], rechazos={}, metricas={})
        self.env = dict(os.environ, ANDESGUARD_MODEL_REGISTRY=str(self.reg), ANDESGUARD_CACHE_DIR=str(self.cache),
                        PORT=str(puerto), ANDESGUARD_CACHE_GRACE_S='0',
                        # salida a Internet bloqueada: un proxy que no existe (solo se usa modo histórico)
                        HTTPS_PROXY='http://127.0.0.1:9', HTTP_PROXY='http://127.0.0.1:9', https_proxy='http://127.0.0.1:9',
                        http_proxy='http://127.0.0.1:9', NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
        for k in ('ANDESGUARD_MODEL', 'ANDESGUARD_MODEL_FALLBACK'): self.env.pop(k, None)
        self.srv = None

    # ---- utilidades ----------------------------------------------------------------------------------------------
    def ok(self, nombre, cond, detalle=None):
        self.inf['verificaciones'].append(dict(nombre=nombre, ok=bool(cond), **({'detalle': detalle} if detalle is not None else {})))
        print(('  OK  ' if cond else '  FALLA ') + nombre + (f' — {str(detalle)[:400]}' if detalle is not None and not cond else ''), flush=True)
        return cond

    def leer_reg(self): return json.loads(self.reg.read_text(encoding='utf-8'))

    def escribir_reg(self, r): self.reg.write_text(json.dumps(r, indent=1, ensure_ascii=False) + '\n')

    def arrancar(self, **extra):
        env = dict(self.env, **extra)
        self.srv = Servidor(self.puerto, env, self.log)
        return self.srv.iniciar()

    def parar(self):
        hwm = self.srv.detener() if self.srv else None
        self.srv = None
        return hwm

    def archivos_cache(self):
        return sorted(p.name for p in self.cache.glob('*.npz'))

    # ---- preparación -----------------------------------------------------------------------------------------------
    def preparar(self):
        prod = json.loads(REG_PROD.read_text(encoding='utf-8'))
        r13 = prod['modelos']['r13']
        cand = copy.deepcopy(r13)
        cand.update(
            nombre='Candidato de ENSAYO (R13 compacto con media de miembros)', estado='candidato',
            descripcion='SOLO PARA EL ENSAYO DE SUSTITUCIÓN (fase 6C). Reutiliza los mismos 7 checkpoints del R13 compacto '
                        '(mismas rutas y sha256) y cambia únicamente la combinación a media simple de los 7 miembros. No es '
                        'una arquitectura nueva ni un modelo entrenado, no tiene submission de Kaggle y no hay evidencia de '
                        'que sea más preciso.',
            combinacion=dict(estrategia='media_miembros', desv='std entre los 7 miembros'),
            metricas_verificadas=None, kaggle=dict(submission=None, nota='Candidato de ensayo: sin submission.'),
            validacion=dict(estado='pendiente'), referencia_historica=None,
            origen=dict(verificado=False, nota='Mismos artefactos que r13 (models/senderismo).'),
            activacion=dict(permitida=False, motivo='Pendiente de validación operativa en el ensayo.'))
        reg = dict(prod, modelos={'r13': r13, CANDIDATO: cand}, activo='r13', anterior=None,
                   descripcion='REGISTRO TEMPORAL DEL ENSAYO 6C (no es el de producción).')
        self.escribir_reg(reg)
        gfs = sorted((Path.home() / '.cache' / 'andesguard-weather').glob('gfs_vivo_*.npz'))
        for g in gfs: shutil.copy2(g, self.cache / g.name)                # copia aislada; la caché habitual no se toca
        self.inf['gfs_sembrado'] = [g.name for g in gfs]
        self.inf['registro_produccion_sha256_inicio'] = sha(REG_PROD)

    # ---- consultas a los 5 endpoints -------------------------------------------------------------------------------
    def consultar(self, etapa):
        s, e = self.srv, {}
        t0 = time.time()
        e['status'] = s.pedir('GET', '/api/meteo/status')
        t1 = time.time()
        e['puntos'] = s.pedir('POST', '/api/meteo/puntos', dict(mode='historico', start_time=INICIO, forecast_hours=24, points=[HUARAZ, LIMA]))
        t2 = time.time()
        e['grid'] = {v: s.pedir('GET', f'/api/meteo/grid?mode=historico&variable={v}&time={HORA_GRID}')
                     for v in ('temperature_c', 'humidity_pct', 'wind_speed_mps')}
        e['grid_gfs'] = s.pedir('GET', f'/api/meteo/grid?mode=historico&source=gfs&variable=temperature_c&time={HORA_GRID}')
        e['sectores'] = s.pedir('POST', '/api/meteo/sectores', dict(mode='historico', start_time=INICIO, forecast_hours=24,
                                                                      sectors=self._sectores(e['puntos'][1])))
        e['ruta'] = s.pedir('GET', '/api/pronostico/laguna69?modo=historico')
        e['status_despues'] = s.pedir('GET', '/api/meteo/status')
        self.inf['metricas'].setdefault('latencias_s', {})[etapa] = dict(status=round(t1 - t0, 3), primera_prediccion=round(t2 - t1, 2),
                                                                          total=round(time.time() - t0, 2))
        self.inf['etapas'][etapa] = e
        self._verificar_contratos(etapa, e)
        return e

    def _sectores(self, puntos):
        st = np.load(ROOT / 'data' / 'static.npz')
        from weather.spatial import bordes
        ye, xe = bordes(st['wrf_lats']), bordes(st['wrf_lons'])
        c = puntos['points'][0]['cells']['ia']; i, j = c['row'], c['col']; m = 1e-6
        una = [[xe[j] + m, ye[i] + m], [xe[j + 1] - m, ye[i] + m], [xe[j + 1] - m, ye[i + 1] - m], [xe[j] + m, ye[i + 1] - m], [xe[j] + m, ye[i] + m]]
        o, s_, e_, n = -77.7, -9.7, -77.4, -9.4
        grande = [[o, s_], [e_, s_], [e_, n], [o, n], [o, s_]]
        return [dict(id='celda_huaraz', geometry=dict(type='Polygon', coordinates=[una])),
                dict(id='entorno_huaraz', geometry=dict(type='Polygon', coordinates=[grande]))]

    def _verificar_contratos(self, etapa, e):
        st, pu, ru, sec = e['status'][1], e['puntos'][1], e['ruta'][1], e['sectores'][1]
        codigos = dict(status=e['status'][0], puntos=e['puntos'][0], sectores=e['sectores'][0], ruta=e['ruta'][0],
                       **{f'grid_{v}': r[0] for v, r in e['grid'].items()}, grid_gfs=e['grid_gfs'][0])
        self.ok(f'{etapa}: HTTP 200 en los 5 endpoints', all(c == 200 for c in codigos.values()), codigos)
        if not all(c == 200 for c in codigos.values()): return
        v = e['status_despues'][1]['model']['model_version']
        ids = dict(puntos=pu['meta']['model_version'], sectores=sec['meta']['model_version'], ruta=ru['meta']['modeloVersion'],
                   **{f'grid_{k}': r[1]['meta']['model_version'] for k, r in e['grid'].items()})
        self.ok(f'{etapa}: misma identidad de modelo en status y en todas las respuestas ({v})', set(ids.values()) == {v}, ids)
        self.ok(f'{etapa}: ruta meta.modeloId = status model.id', ru['meta']['modeloId'] == e['status_despues'][1]['model']['id'])
        g = e['grid']['temperature_c'][1]
        self.ok(f'{etapa}: grid 70×35, fila 0 = sur, 3 km', len(g['values']) == 70 and all(len(r) == 35 for r in g['values'])
                and g['latitudes'][0] < g['latitudes'][-1] and g['meta']['resolution_km'] == 3)
        gg = e['grid_gfs'][1]
        self.ok(f'{etapa}: grid GFS nativo 17×13 (no depende del modelo)', len(gg['values']) == 17 and len(gg['values'][0]) == 13)
        p = pu['points'][0]; c = p['cells']['ia']; i, j = c['row'], c['col']
        hora = next(x for x in p['series'] if x['time'] == HORA_GRID)
        corr = {k: (hora['ia'][k], e['grid'][k][1]['values'][i][j]) for k in e['grid']}
        self.ok(f'{etapa}: grid[celda] = serie del punto (T, RH, viento)', all(a == b for a, b in corr.values()), corr)
        self.ok(f'{etapa}: punto fuera del dominio sin valores', pu['points'][1]['coverage']['ia'] is False
                and all(x['ia'] is None for x in pu['points'][1]['series']))
        self.ok(f'{etapa}: unidades declaradas', pu['meta'].get('units', {}).get('temperature_c') == '°C' or 'units' in pu['meta'])
        s0 = next(x for x in sec['sectors'] if x['id'] == 'celda_huaraz')
        h = next(x for x in s0['series'] if x['time'] == HORA_GRID)
        tv = e['grid']['temperature_c'][1]['values'][i][j]
        self.ok(f'{etapa}: sector de una celda: min = media = max = grid', s0['coverage']['cell_count'] == 1
                and h['temperature_c']['mean'] == tv and h['temperature_c']['min'] == h['temperature_c']['max'] == tv,
                dict(sector=h['temperature_c'], grid=tv))
        s1 = next(x for x in sec['sectors'] if x['id'] == 'entorno_huaraz')
        h1 = next(x for x in s1['series'] if x['time'] == HORA_GRID)
        self.ok(f'{etapa}: sector amplio: min ≤ media ≤ max y cobertura 100 %', h1['temperature_c']['min'] <= h1['temperature_c']['mean']
                <= h1['temperature_c']['max'] and s1['coverage']['coverage_pct'] == 100.0 and s1['coverage']['cell_count'] > 1)
        ia = np.array(ru['ia'])
        self.ok(f'{etapa}: ruta laguna69 ia (72, 15, 4) y meta de las fases 1–5', ia.shape == (72, 15, 4)
                and {'modo', 'fuente', 'horas', 'modelos', 'familias'} <= set(ru['meta']), ia.shape)
        md = e['status_despues'][1]['model']
        self.ok(f'{etapa}: status sin métricas atribuidas', md['verified_metrics'] is None and md['declared_metrics'] is None)

    # ---- concurrencia ---------------------------------------------------------------------------------------------
    def concurrencia(self, etapa):
        n0 = self.srv.pedir('GET', '/api/meteo/status')[1]['metrics']['inferences']
        res, hilos = [], []
        def tarea(fn): res.append(fn())
        trabajos = [lambda: self.srv.pedir('POST', '/api/meteo/puntos', dict(mode='historico', start_time=INICIO_CONC, forecast_hours=24, points=[HUARAZ]))] * 4
        trabajos += [lambda: self.srv.pedir('GET', '/api/meteo/grid?mode=historico&variable=temperature_c&time=2024-07-20T12:00:00Z'),
                     lambda: self.srv.pedir('POST', '/api/meteo/sectores', dict(mode='historico', start_time=INICIO_CONC, forecast_hours=24,
                                                                                 sectors=self._sectores(self.inf['etapas'][etapa]['puntos'][1])[1:]))]
        for f in trabajos: hilos.append(threading.Thread(target=tarea, args=(f,)))
        [h.start() for h in hilos]; [h.join() for h in hilos]
        st = self.srv.pedir('GET', '/api/meteo/status')[1]['metrics']
        d = st['inferences'] - n0
        self.ok(f'{etapa}: 6 solicitudes simultáneas de una ventana nueva -> 1 inferencia compartida',
                all(c == 200 for c, _ in res) and d == 1, dict(codigos=[c for c, _ in res], inferencias=d))
        self.inf['metricas'].setdefault('concurrencia', {})[etapa] = dict(solicitudes=len(res), inferencias=d,
                                                                          esperas=st['prediction_cache'].get('waited_for_inflight'))

    # ---- flujo principal --------------------------------------------------------------------------------------------
    def validar(self, id):
        out = {}
        for modo, extra in (('estatica', []), ('inferencia', ['--inferencia'])):
            dest = self.tmp / f'validacion_{id}_{modo}.json'
            code, so, se, dur = cli(['weather.validar_modelo', id, '--registro', str(self.reg), '--salida', str(dest)] + extra, self.env)
            out[modo] = dict(codigo_salida=code, duracion_s=dur, informe=json.loads(dest.read_text(encoding='utf-8')) if dest.exists() else None, stderr=se[-500:])
        return out

    def ejecutar(self):
        self.preparar()
        print('== A: servidor con el R13 compacto (registro temporal)', flush=True)
        arranque = self.arrancar()
        A = self.consultar('A')
        self.concurrencia('A')
        st = A['status_despues'][1]
        vA = st['model']['model_version']
        self.inf['metricas']['arranque_s'] = dict(A=arranque)
        self.inf['metricas']['inferencias'] = dict(A=st['metrics']['inferences'])
        self.ok('A: modelo r13 «R13 compacto» activo', st['model']['id'] == 'r13' and st['model']['name'] == 'R13 compacto')
        self.ok('A: GFS vivo sembrado visible sin descargar', bool(self.inf['gfs_sembrado']) == bool(st['cache'].get('live_gfs_saved')),
                st['cache'].get('live_gfs_saved'))
        cacheA = self.archivos_cache(); self.inf['cache'] = dict(A=cacheA)
        self.inf['metricas']['rss_max_mb'] = dict(A=self.parar())

        print('== C: validación del candidato y del R13 (CLI real)', flush=True)
        val = {i: self.validar(i) for i in ('r13', CANDIDATO)}
        self.inf['validacion'] = val
        for i, v in val.items():
            ie = v['estatica']['informe']; ii = v['inferencia']['informe']
            self.ok(f'validación estática {i}: 0 errores', v['estatica']['codigo_salida'] == 0 and ie['ok'] and not ie['validacion_operativa'])
            self.ok(f'validación operativa {i}: inferencia OK, 0 no finitos, unidades compatibles',
                    v['inferencia']['codigo_salida'] == 0 and ii['validacion_operativa'] and ii['inferencia']['no_finitos'] == 0
                    and ii['inferencia']['unidades_compatibles'])
        vB_val = val[CANDIDATO]['inferencia']['informe']['model_version']
        self.ok('A y B tienen identidades de inferencia distintas', vA != vB_val and val['r13']['inferencia']['informe']['model_version'] == vA,
                dict(A=vA, B=vB_val))

        print('== D/E: autorización explícita en el registro temporal y weather.activar', flush=True)
        r = self.leer_reg(); h0 = sha(self.reg)
        code, so, se, _ = cli(['weather.activar', CANDIDATO, '--registro', str(self.reg)], self.env)
        self.ok('activar sin autorización -> rechazado y registro intacto', code == 1 and sha(self.reg) == h0, se.strip()[-200:])
        informe_B = self.tmp / f'validacion_{CANDIDATO}_inferencia.json'
        r['modelos'][CANDIDATO]['activacion'] = dict(
            permitida=True, model_version_validada=vB_val, informe_operativo=dict(archivo=str(informe_B), sha256=sha(informe_B)),
            motivo='Autorización del ENSAYO 6C (simula la decisión humana tras revisar el informe operativo).')
        r['modelos'][CANDIDATO]['validacion'] = dict(estado='validado_operativamente_ensayo', informe_inferencia=str(informe_B))
        self.escribir_reg(r)
        code, so, se, _ = cli(['weather.activar', CANDIDATO, '--registro', str(self.reg)], self.env)
        r = self.leer_reg()
        self.ok('weather.activar candidato: activo = candidato, anterior = r13', code == 0 and r['activo'] == CANDIDATO and r['anterior'] == 'r13', so.strip())

        print('== F/G: reinicio con el candidato', flush=True)
        self.inf['metricas']['arranque_s']['B'] = self.arrancar()
        B = self.consultar('B')
        stB = B['status_despues'][1]; vB = stB['model']['model_version']
        self.ok('B: status identifica al candidato de ensayo', stB['model']['id'] == CANDIDATO and vB == vB_val and stB['model']['combination'] == 'media_miembros')
        self.inf['metricas']['inferencias']['B'] = stB['metrics']['inferences']
        self.ok('B: no reutiliza predicciones de A (0 aciertos de disco, ≥1 inferencia)', stB['metrics']['prediction_cache']['disk_hits'] == 0
                and stB['metrics']['inferences'] >= 1, stB['metrics']['prediction_cache'])
        dif = self._diferencias(A, B)
        self.inf['metricas']['diferencia_A_B'] = dif
        self.ok('B: predicciones IA distintas de A (y GFS idéntico)', dif['ia_max_abs'] > 0 and dif['gfs_max_abs'] == 0, dif)
        self.concurrencia('B')
        cacheB = self.archivos_cache(); self.inf['cache']['B'] = cacheB
        predA = [f for f in cacheA if f.startswith('pred_')]
        self.ok('B: las predicciones de A se invalidan en disco (version_modelo) y el GFS sembrado se conserva',
                not (set(predA) & set(cacheB)) and all(g in cacheB for g in self.inf['gfs_sembrado']),
                dict(predA=predA, cacheB=cacheB, borrados=stB['cache']['maintenance'].get('removed_total')))
        self.inf['metricas']['rss_max_mb']['B'] = self.parar()

        print('== H/I/J: weather.activar --revertir y reinicio', flush=True)
        code, so, se, _ = cli(['weather.activar', '--revertir', '--registro', str(self.reg)], self.env)
        r = self.leer_reg()
        self.ok('revertir: activo = r13, anterior = candidato', code == 0 and r['activo'] == 'r13' and r['anterior'] == CANDIDATO, so.strip())
        self.inf['metricas']['arranque_s']['A2'] = self.arrancar()
        A2 = self.consultar('A2')
        stA2 = A2['status_despues'][1]
        self.ok('A2: vuelve el R13 compacto con su identidad', stA2['model']['id'] == 'r13' and stA2['model']['model_version'] == vA)
        dif2 = self._diferencias(A, A2)
        self.inf['metricas']['diferencia_A_A2'] = dif2
        self.ok('A2: predicciones idénticas a las originales de A (diferencia 0)', dif2['ia_max_abs'] == 0 and dif2['gfs_max_abs'] == 0, dif2)
        dist = {k: hojas_distintas(sin_volatiles(A[k]), sin_volatiles(A2[k])) for k in ('puntos', 'grid', 'sectores', 'ruta')}
        self.inf['diferencias_json_A_A2'] = dist
        self.ok('A2: respuestas completas iguales a A (salvo tiempos y métricas)', not any(dist.values()), dist)
        self.inf['metricas']['inferencias']['A2'] = stA2['metrics']['inferences']
        self.inf['cache']['A2'] = self.archivos_cache()
        self.ok('A2: las predicciones de B se invalidan al volver a A; A se recalcula', stA2['metrics']['prediction_cache']['disk_hits'] == 0
                and stA2['metrics']['inferences'] >= 1 and not (set(f for f in cacheB if f.startswith('pred_')) & set(self.inf['cache']['A2'])))
        self.inf['metricas']['rss_max_mb']['A2'] = self.parar()

        print('== Rechazos y recuperación', flush=True)
        self.rechazos(vA)
        self.inf['registro_produccion_sha256_fin'] = sha(REG_PROD)
        self.ok('registro de producción intacto', self.inf['registro_produccion_sha256_fin'] == self.inf['registro_produccion_sha256_inicio'])

    def _diferencias(self, X, Y):
        def campos(e):
            ia = [np.array(e['grid'][v][1]['values'], float) for v in sorted(e['grid'])]
            ia.append(np.array(e['ruta'][1]['ia'], float))
            ia.append(np.array([[s['ia'][k] for k in sorted(s['ia'])] for s in e['puntos'][1]['points'][0]['series']], float))
            gfs = [np.array(e['grid_gfs'][1]['values'], float), np.array(e['ruta'][1]['gfs'], float)]
            return ia, gfs
        ia1, g1 = campos(X); ia2, g2 = campos(Y)
        d = [np.nanmax(np.abs(a - b)) for a, b in zip(ia1, ia2)]
        por = {v: float(np.nanmax(np.abs(a - b))) for v, a, b in zip(sorted(X['grid']), ia1, ia2)}
        return dict(ia_max_abs=float(max(d)), ia_grid_por_variable=por, ruta_ia_max_abs=float(d[-2]),
                    gfs_max_abs=float(max(np.nanmax(np.abs(a - b)) for a, b in zip(g1, g2))))

    # ---- rechazos --------------------------------------------------------------------------------------------------
    def rechazos(self, vA):
        r = self.leer_reg(); base = r['modelos']['r13']
        def var(**cambios):
            s = copy.deepcopy(base); s.update(nombre='ensayo de rechazo', estado='candidato', referencia_historica=None,
                                             activacion=dict(permitida=True)); s.update(cambios); return s
        falta = var(); falta['familias'] = copy.deepcopy(base['familias']); falta['familias']['Warp + orografía'] = ['full_r8_warp_oro', 'full_ensayo_inexistente']
        falta['miembros'] = dict(base['miembros'], full_ensayo_inexistente=dict(artefactos={f: dict(sha256='0' * 64) for f in ('model.pt', 'stats.npz', 'args.json')}))
        hashmal = var(); hashmal['miembros'] = copy.deepcopy(base['miembros']); hashmal['miembros']['full_r8_warp_oro']['artefactos']['model.pt']['sha256'] = 'f' * 64
        sincampo = var(); sincampo.pop('activacion')
        alterado = var(activacion=copy.deepcopy(base['activacion'])); alterado['activacion']['informe_operativo']['sha256'] = '0' * 64
        casos = dict(
            rech_sin_evidencia=var(),                     # estática OK, permitida = true, pero sin evidencia operativa
            rech_informe_alterado=alterado,
            rech_plantilla=var(plantilla=True, estado='plantilla'),
            rech_checkpoint_faltante=falta,
            rech_hash=hashmal,
            rech_dependencia=var(arquitectura=dict(base['arquitectura'], dependencias=['modulo_inexistente_ensayo_6c'])),
            rech_plan=var(combinacion=dict(estrategia='ponderada', weights=[0.5] * 7)),
            rech_no_autorizado=var(activacion=dict(permitida=False)),
            rech_sin_campo_activacion=sincampo,
            rech_validacion_desfasada=var(activacion=dict(permitida=True, model_version_validada='r13-000000000000')),
            # Pasa la validación estática pero falla al cargar: Corrida9 no puede cargar estados de la U-Net R12 (strict)
            err_carga=var(arquitectura=dict(adaptador='corrida_torch', cargador='modelo_r9.Corrida9',
                                            codigo=['modelo.py', 'modelo_r6.py', 'modelo_r7.py', 'modelo_r8.py', 'modelo_r9.py'])),
        )
        r['modelos'].update(casos); self.escribir_reg(r)
        h = sha(self.reg)
        res = {}
        for i in [c for c in casos if c != 'err_carga'] + ['no_registrado_ensayo']:
            code, so, se, _ = cli(['weather.activar', i, '--registro', str(self.reg)], self.env)
            res[i] = dict(codigo_salida=code, motivo=(se or so).strip()[-400:], registro_intacto=sha(self.reg) == h)
        self.inf['rechazos']['activar'] = res
        esperados_rechazo = set(casos) - {'err_carga'} | {'no_registrado_ensayo'}
        self.ok(f'activar rechaza los {len(esperados_rechazo)} casos inválidos (exit 1) sin tocar el registro',
                all(res[i]['codigo_salida'] == 1 and res[i]['registro_intacto'] for i in esperados_rechazo),
                {i: res[i]['codigo_salida'] for i in esperados_rechazo})
        # err_carga pasa la validación ESTÁTICA, pero no carga. Sin evidencia operativa, activar lo rechaza; su
        # validación --inferencia falla, y ese informe (real) tampoco sirve para autorizarlo.
        code, so, se, _ = cli(['weather.activar', 'err_carga', '--registro', str(self.reg)], self.env)
        self.inf['rechazos']['err_carga_activar_sin_evidencia'] = dict(codigo_salida=code, motivo=(se or so).strip()[-300:], registro_intacto=sha(self.reg) == h)
        self.ok('err_carga sin evidencia operativa: activar lo rechaza y el registro no cambia', code == 1 and sha(self.reg) == h)
        inf_err = self.tmp / 'validacion_err_carga_inferencia.json'
        code, so, se, _ = cli(['weather.validar_modelo', 'err_carga', '--registro', str(self.reg), '--inferencia', '--salida', str(inf_err)], self.env)
        inf = json.loads(inf_err.read_text(encoding='utf-8')) if inf_err.exists() else {}
        self.inf['rechazos']['err_carga_validacion'] = dict(codigo_salida=code, ok=inf.get('ok'), estatica_ok=not inf.get('errores'),
                                                            validacion_operativa=inf.get('validacion_operativa'), inferencia=inf.get('inferencia'))
        self.ok('err_carga: estática OK pero la validación operativa falla (exit 1)', code == 1 and not inf.get('errores')
                and inf.get('inferencia', {}).get('ok') is False and inf.get('validacion_operativa') is False, inf.get('inferencia'))
        r = self.leer_reg(); r['modelos']['err_carga']['activacion'] = dict(
            permitida=True, model_version_validada=inf.get('model_version'), informe_operativo=dict(archivo=str(inf_err), sha256=sha(inf_err)))
        self.escribir_reg(r); h2 = sha(self.reg)
        code2, so2, se2, _ = cli(['weather.activar', 'err_carga', '--registro', str(self.reg)], self.env)
        self.inf['rechazos']['err_carga_activar_con_informe_fallido'] = dict(codigo_salida=code2, motivo=(se2 or so2).strip()[-300:],
                                                                             registro_intacto=sha(self.reg) == h2)
        self.ok('err_carga con su informe operativo FALLIDO enlazado: activar lo rechaza', code2 == 1 and sha(self.reg) == h2)
        # Defensa en profundidad: un informe FALSIFICADO (simulado aquí a propósito) supera la política del registro,
        # porque el sha256 fija qué informe revisó la persona, no prueba que sea auténtico. El servidor sigue sin
        # caer a otro modelo: el fallo de carga da 503.
        falso = self.tmp / 'informe_err_carga_FALSIFICADO.json'
        falso.write_text(json.dumps(dict(id='err_carga', tipo='estatica+inferencia', ok=True, validacion_operativa=True,
                                         model_version=inf.get('model_version'), inferencia=dict(ok=True, version=inf.get('model_version')),
                                         simulado_para_ensayo='INFORME FALSO: solo para probar el 503 sin respaldo')))
        r = self.leer_reg(); r['modelos']['err_carga']['activacion']['informe_operativo'] = dict(archivo=str(falso), sha256=sha(falso))
        r['activo'], r['anterior'] = 'r13', None; self.escribir_reg(r)

        srv = {}
        # ANDESGUARD_MODEL no elude las restricciones; sin respaldo silencioso
        for i in ('rech_sin_campo_activacion', 'rech_no_autorizado', 'rech_sin_evidencia', 'rech_hash', 'no_registrado_ensayo'):
            self.arrancar(ANDESGUARD_MODEL=i)
            st = self.srv.pedir('GET', '/api/meteo/status')[1]
            pu = self.srv.pedir('POST', '/api/meteo/puntos', dict(mode='historico', start_time=INICIO, forecast_hours=6, points=[HUARAZ]))
            srv[i] = dict(status_available=st['model']['available'], status_error=st['model'].get('error', '')[:300],
                          puntos_http=pu[0], puntos_codigo=(pu[1] or {}).get('error', {}).get('code') if isinstance((pu[1] or {}).get('error'), dict) else (pu[1] or {}).get('code'))
            self.parar()
            self.ok(f'ANDESGUARD_MODEL={i}: rechazado, 503 sin respaldo silencioso', not st['model']['available'] and pu[0] == 503, srv[i])
        # error de carga/inferencia en servicio: 503, no cambia de modelo
        self.arrancar(ANDESGUARD_MODEL='err_carga')
        st = self.srv.pedir('GET', '/api/meteo/status')[1]
        pu = self.srv.pedir('POST', '/api/meteo/puntos', dict(mode='historico', start_time=INICIO, forecast_hours=6, points=[HUARAZ]))
        st2 = self.srv.pedir('GET', '/api/meteo/status')[1]
        srv['err_carga'] = dict(status_id=st['model'].get('id'), puntos_http=pu[0], errores=[e.get('type') for e in st2.get('recent_errors', [])][-3:],
                                failed_inferences=st2['metrics'].get('failed_inferences'))
        self.parar()
        self.ok('err_carga en servicio: 503 model_unavailable, sin respaldo', pu[0] == 503 and st['model'].get('id') == 'err_carga', srv['err_carga'])
        # respaldo EXPLÍCITO: identidad real del modelo que predice
        self.arrancar(ANDESGUARD_MODEL='rech_hash', ANDESGUARD_MODEL_FALLBACK='r13')
        st = self.srv.pedir('GET', '/api/meteo/status')[1]
        pu = self.srv.pedir('POST', '/api/meteo/puntos', dict(mode='historico', start_time=INICIO, forecast_hours=24, points=[HUARAZ, LIMA]))
        ru = self.srv.pedir('GET', '/api/pronostico/laguna69?modo=historico')
        srv['respaldo_explicito'] = dict(status_id=st['model']['id'], fallback=st['model']['fallback'],
                                         avisos=[w['code'] for w in st['warnings']], puntos_version=pu[1]['meta']['model_version'],
                                         ruta=(ru[1]['meta']['modeloId'], ru[1]['meta']['modeloVersion']))
        iguales = pu[1]['points'] == self.inf['etapas']['A']['puntos'][1]['points']
        self.parar()
        self.ok('respaldo explícito: status y respuestas identifican a r13 (el que predice) y avisan', st['model']['id'] == 'r13'
                and st['model']['fallback']['used'] and st['model']['fallback']['requested'] == 'rech_hash' and 'model_fallback' in srv['respaldo_explicito']['avisos']
                and pu[1]['meta']['model_version'] == vA and ru[1]['meta'] and srv['respaldo_explicito']['ruta'] == ('r13', vA) and iguales,
                srv['respaldo_explicito'])
        # el respaldo explícito también tiene que estar autorizado y validado
        self.arrancar(ANDESGUARD_MODEL='rech_hash', ANDESGUARD_MODEL_FALLBACK='rech_sin_evidencia')
        st = self.srv.pedir('GET', '/api/meteo/status')[1]
        pu = self.srv.pedir('POST', '/api/meteo/puntos', dict(mode='historico', start_time=INICIO, forecast_hours=6, points=[HUARAZ]))
        srv['respaldo_no_autorizado'] = dict(status_available=st['model']['available'], status_error=st['model'].get('error', '')[:300], puntos_http=pu[0])
        self.parar()
        self.ok('respaldo explícito sin evidencia operativa: también rechazado (503)', not st['model']['available'] and pu[0] == 503, srv['respaldo_no_autorizado'])
        self.inf['rechazos']['servidor'] = srv
        self.ok('registro temporal: activo sigue en r13 tras todos los rechazos', self.leer_reg()['activo'] == 'r13')

    def limpiar(self):
        if self.srv: self.parar()
        self.log.close()
        if not self.conservar: shutil.rmtree(self.tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--salida', required=True); ap.add_argument('--puerto', type=int, default=8761)
    ap.add_argument('--conservar', action='store_true', help='no borrar la carpeta temporal (para inspección)')
    a = ap.parse_args()
    sys.path[:0] = [str(ROOT), str(APP)]
    e = Ensayo(a.puerto, a.conservar)
    try:
        e.ejecutar()
    finally:
        e.limpiar()
        inf = e.inf
        for et in inf['etapas'].values():                 # el informe guarda resúmenes, no los campos completos
            for k in ('grid', 'ruta', 'puntos', 'sectores', 'grid_gfs'):
                if k in et: et[k] = '<omitido en el informe>'
        inf['resumen'] = dict(verificaciones=len(inf['verificaciones']), fallidas=[v['nombre'] for v in inf['verificaciones'] if not v['ok']])
        Path(a.salida).write_text(json.dumps(inf, indent=1, ensure_ascii=False, default=str) + '\n')
        print(json.dumps(inf['resumen'], ensure_ascii=False))
    return 0 if not inf['resumen']['fallidas'] else 1


if __name__ == '__main__':
    sys.exit(main())
