"""Pruebas de carga reproducibles del servidor HTTP local (app/senderismo.py) y de /api/meteo/*.

Solo biblioteca estándar. Arranca su propio servidor en un puerto local, lanza N clientes concurrentes en bucle cerrado
(sin pausas) durante un tiempo fijo y mide latencias, códigos, tamaños, RSS y CPU del servidor, y las descargas,
inferencias y aciertos de caché (diferencias de /api/meteo/status antes y después de cada nivel).

Nunca carga Open-Meteo:
  - Modo `historico` (por defecto): GFS oficial de data/test.npz y la caché de disco real (precalentada).
  - Modo `simulado`: proveedor GFS simulado (datos de test.npz con horas desplazadas a la hora actual), caché vacía en
    una carpeta temporal y el modelo R13 real. Sirve para medir la caché fría y las solicitudes simultáneas.

Ejemplos (desde la raíz del repositorio, con el venv del servicio activo):
  python app/tests/weather/carga_http.py --escenarios status,puntos,grid,sectores,mixto --clientes 1,10,25,50,100
  python app/tests/weather/carga_http.py --escenarios frio --clientes 1,10,25,50,100
  python app/tests/weather/carga_http.py --escenarios grandes --clientes 1,10,25 --gzip
  python app/tests/weather/carga_http.py --compresion          # tamaño y CPU de gzip por respuesta (en proceso)

Resultados: JSON en --salida (por defecto ./carga_resultados.json) y tabla Markdown por pantalla.
Una prueba con N clientes locales en la misma máquina NO equivale a N usuarios reales en producción: comparten CPU con
el servidor, no hay red móvil y cada cliente envía solicitudes sin pausa.
"""
import argparse
import gzip
import http.client
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / 'app'
HZ = os.sysconf('SC_CLK_TCK')

# Dominio de 3 km (aprox.) para generar puntos y sectores dentro de la grilla
LAT0, LAT1, LON0, LON1 = -10.25, -8.42, -78.02, -77.12
INICIO_HIST = datetime(2024, 7, 15, 5, tzinfo=timezone.utc)
VARIABLES = ('temperature_c', 'humidity_pct', 'u_mps', 'v_mps', 'wind_speed_mps')


# ---------------------------------------------------------------------------------------------------------------
# Servidor (subproceso). `--servir PUERTO [--simulado]`
# ---------------------------------------------------------------------------------------------------------------
class ClienteSimulado:
    """Proveedor GFS controlado: devuelve horas reales de test.npz reetiquetadas alrededor de la hora actual."""
    def __init__(self, demora_s):
        import numpy as np
        from weather.config import config
        self.cfg, self.demora = config(), demora_s
        with np.load(ROOT / 'data' / 'test.npz', allow_pickle=False) as d:
            X, t = d['X'], d['times'].astype(str)
        i0 = list(t).index('2024070300')                     # tramo continuo de test.npz (hasta 2024073023)
        self.X = X[i0:i0 + 400]
        self.stats, self._lock = Counter(), threading.Lock()

    def enfriamiento_restante(self): return 0.0

    def corrida(self):
        self.stats['solicitudes'] += 1
        h = int(time.time() // 21600 * 21600)
        return {'ncep_gfs025': h, 'ncep_gfs013': h}

    def descargar_grilla(self, past_hours=None, forecast_hours=None, start_date=None, end_date=None, sin_ajuste_altitud=None):
        import numpy as np
        with self._lock:
            self.stats['solicitudes'] += 5; self.stats['descargas_completas'] += 1
        time.sleep(self.demora)
        ahora = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        n = past_hours + forecast_hours
        t = np.array([(ahora - timedelta(hours=past_hours - i)).strftime('%Y%m%d%H') for i in range(n)])
        return self.X[:n].copy(), t, dict(solicitudes=5, segundos=self.demora, url='simulado')


def servir(puerto, simulado, demora_s):
    for p in (str(ROOT), str(APP)):
        if p not in sys.path: sys.path.insert(0, p)
    os.chdir(APP)
    import logging
    logging.basicConfig(level=logging.WARNING)
    import weather.forecast as F
    import senderismo
    if simulado:
        F._SERVICIO = F.ServicioMeteo(cliente=ClienteSimulado(demora_s))
    senderismo.App.log_message = lambda *a, **k: None     # sin una línea de log por solicitud
    # Mismo servidor que `python app/senderismo.py`; CARGA_BACKLOG permite reproducir la cola por defecto (5)
    if os.environ.get('CARGA_BACKLOG'): senderismo.Servidor.request_queue_size = int(os.environ['CARGA_BACKLOG'])
    srv = senderismo.Servidor(('127.0.0.1', puerto), senderismo.App)
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    try: srv.serve_forever()
    except KeyboardInterrupt: pass


def puerto_libre():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]


class Servidor:
    def __init__(self, simulado=False, demora_s=2.0, extra_env=None):
        self.puerto = puerto_libre()
        env = {k: v for k, v in os.environ.items() if not k.startswith('ANDESGUARD_')}
        self.cache_tmp = None
        if simulado:
            self.cache_tmp = tempfile.mkdtemp(prefix='andesguard-carga-')
            env['ANDESGUARD_CACHE_DIR'] = self.cache_tmp
        env.update(extra_env or {})
        args = [sys.executable, __file__, '--servir', str(self.puerto), '--demora', str(demora_s)] + (['--simulado'] if simulado else [])
        self.proc = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for _ in range(300):
            try:
                c = http.client.HTTPConnection('127.0.0.1', self.puerto, timeout=1); c.request('GET', '/index.html'); c.getresponse().read(); c.close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError('El servidor no arrancó: ' + self.proc.stderr.read().decode()[-2000:])

    def rss_mb(self):
        try:
            for l in open(f'/proc/{self.proc.pid}/status'):
                if l.startswith('VmRSS'): return int(l.split()[1]) / 1024
        except OSError: return None

    def hwm_mb(self):
        for l in open(f'/proc/{self.proc.pid}/status'):
            if l.startswith('VmHWM'): return int(l.split()[1]) / 1024

    def cpu_s(self):
        c = open(f'/proc/{self.proc.pid}/stat').read().rsplit(')', 1)[1].split()
        return (int(c[11]) + int(c[12])) / HZ

    def hilos(self):
        for l in open(f'/proc/{self.proc.pid}/status'):
            if l.startswith('Threads'): return int(l.split()[1])

    def cerrar(self):
        self.proc.terminate()
        try: self.proc.wait(15)
        except subprocess.TimeoutExpired: self.proc.kill()
        if self.cache_tmp:
            import shutil
            shutil.rmtree(self.cache_tmp, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------
# Generadores de solicitudes
# ---------------------------------------------------------------------------------------------------------------
def poligono(rng, n_vert=5, tam=(0.03, 0.15)):
    import math
    cx, cy = rng.uniform(LON0 + 0.1, LON1 - 0.1), rng.uniform(LAT0 + 0.1, LAT1 - 0.1); r = rng.uniform(*tam)
    pts = [[round(cx + r * math.cos(2 * math.pi * k / n_vert), 5), round(cy + r * math.sin(2 * math.pi * k / n_vert), 5)] for k in range(n_vert)]
    return dict(type='Polygon', coordinates=[pts + [pts[0]]])


def hora_hist(rng, horas=72):
    return (INICIO_HIST + timedelta(hours=rng.randrange(horas))).strftime('%Y-%m-%dT%H:00:00Z')


def gen_status(rng, modo): return ('GET', '/api/meteo/status', None)


def gen_puntos(rng, modo):
    pts = [dict(id=f'p{i}', latitude=round(rng.uniform(LAT0, LAT1), 4), longitude=round(rng.uniform(LON0, LON1), 4)) for i in range(rng.randint(1, 10))]
    return ('POST', '/api/meteo/puntos', dict(mode=modo, forecast_hours=24, points=pts))


def gen_grid(rng, modo):
    fuente = 'gfs' if rng.random() < 0.2 else 'ia'
    q = f'variable={rng.choice(VARIABLES)}&source={fuente}&mode={modo}'
    if modo == 'historico': q += f'&time={hora_hist(rng)}'
    return ('GET', '/api/meteo/grid?' + q, None)


def gen_sectores(rng, modo):
    secs = [dict(id=f's{i}', geometry=poligono(rng, rng.randint(4, 12))) for i in range(rng.randint(1, 5))]
    return ('POST', '/api/meteo/sectores', dict(mode=modo, forecast_hours=24, include_cells=False, sectors=secs))


def gen_mixto(rng, modo):
    return rng.choice((gen_status, gen_puntos, gen_grid, gen_sectores))(rng, modo)


# Ventanas temporales distintas en histórico: inicios en 6 días -> varios bloques de predicción (recortes por días)
INICIOS_VENTANAS = [(datetime(2024, 7, d, 12, tzinfo=timezone.utc)) for d in (5, 9, 13, 17, 21, 25)]


def gen_ventanas(rng, modo):
    ini = rng.choice(INICIOS_VENTANAS) + timedelta(hours=rng.randrange(0, 12))
    h = rng.choice((6, 24, 48, 72))
    if rng.random() < 0.5:
        return ('POST', '/api/meteo/puntos', dict(mode='historico', forecast_hours=h, start_time=ini.strftime('%Y-%m-%dT%H:00:00Z'),
                                                  points=[dict(id='a', latitude=-9.53, longitude=-77.53)]))
    return ('POST', '/api/meteo/sectores', dict(mode='historico', forecast_hours=h, start_time=ini.strftime('%Y-%m-%dT%H:00:00Z'),
                                                include_cells=False, sectors=[dict(id='a', geometry=poligono(rng))]))


def cuerpo_100_puntos(modo):
    r = random.Random(7)
    return dict(mode=modo, forecast_hours=72, points=[dict(id=f'p{i}', latitude=round(r.uniform(LAT0, LAT1), 4),
                                                           longitude=round(r.uniform(LON0, LON1), 4)) for i in range(100)])


def cuerpo_50_sectores(modo, include_cells=True):
    r = random.Random(11)
    return dict(mode=modo, forecast_hours=72, include_cells=include_cells,
                sectors=[dict(id=f's{i}', geometry=poligono(r, 199, (0.05, 0.2))) for i in range(50)])   # 50 × 200 = 10 000 vértices (límite)


def gen_grandes(rng, modo):
    if rng.random() < 0.5: return ('POST', '/api/meteo/puntos', cuerpo_100_puntos(modo))
    return ('POST', '/api/meteo/sectores', cuerpo_50_sectores(modo, include_cells=False))


def gen_frio(rng, modo):
    return rng.choice((gen_puntos, gen_grid, gen_sectores))(rng, 'vivo')


ESCENARIOS = dict(status=gen_status, puntos=gen_puntos, grid=gen_grid, sectores=gen_sectores, mixto=gen_mixto,
                  ventanas=gen_ventanas, grandes=gen_grandes, frio=gen_frio)


# ---------------------------------------------------------------------------------------------------------------
# Cliente HTTP y medición
# ---------------------------------------------------------------------------------------------------------------
def pedir(puerto, metodo, ruta, cuerpo, gz=False, timeout=300):
    datos = None if cuerpo is None else json.dumps(cuerpo).encode()
    enc = {'Content-Type': 'application/json'} if datos is not None else {}
    if gz: enc['Accept-Encoding'] = 'gzip'
    t0 = time.perf_counter()
    c = http.client.HTTPConnection('127.0.0.1', puerto, timeout=timeout)
    try:
        c.request(metodo, ruta, body=datos, headers=enc)
        r = c.getresponse(); b = r.read(); st = r.status
        if r.getheader('Content-Encoding') == 'gzip': plano = len(gzip.decompress(b))
        else: plano = len(b)
        return st, time.perf_counter() - t0, len(b), plano
    except Exception as e:
        return f'error:{type(e).__name__}', time.perf_counter() - t0, 0, 0
    finally:
        c.close()


def status(puerto):
    c = http.client.HTTPConnection('127.0.0.1', puerto, timeout=60)
    c.request('GET', '/api/meteo/status'); s = json.loads(c.getresponse().read()); c.close()
    return s


def resumen_metricas(s):
    m = s['metrics']
    return dict(inferencias=m['inferences'], descargas=m['gfs_downloads'], renovaciones=m['renewals_without_download'],
                hits_memoria=m['prediction_cache']['memory_hits'], hits_solapados=m['prediction_cache'].get('overlap_hits', 0),
                hits_disco=m['prediction_cache']['disk_hits'],
                fallos_cache=m['prediction_cache']['misses'], esperas_en_curso=m['prediction_cache']['waited_for_inflight'],
                solicitudes_proveedor=s['provider']['requests'])


def pct(v, p):
    if not v: return None
    v = sorted(v); k = max(0, min(len(v) - 1, int(round(p / 100 * len(v) + 0.5)) - 1))
    return v[k]


def nivel(srv, generador, modo, clientes, duracion, gz, simultaneo=False, max_rss_mb=8000):
    """Ejecuta un nivel de carga. `simultaneo`: cada cliente envía UNA solicitud y todos salen a la vez (barrera)."""
    lat, codigos, bytes_red, bytes_json, lock = [], Counter(), [], [], threading.Lock()
    antes = resumen_metricas(status(srv.puerto))
    fin = time.perf_counter() + duracion
    barrera = threading.Barrier(clientes)
    detener = threading.Event()
    muestras = []

    def cliente(i):
        rng = random.Random(1000 + i)
        try: barrera.wait(30)
        except threading.BrokenBarrierError: pass
        while not detener.is_set():
            m, ruta, cuerpo = generador(rng, modo)
            st, dt, nb, nj = pedir(srv.puerto, m, ruta, cuerpo, gz)
            with lock:
                lat.append(dt); codigos[str(st)] += 1; bytes_red.append(nb); bytes_json.append(nj)
            if simultaneo or time.perf_counter() > fin: break

    def monitor():
        while not detener.is_set():
            muestras.append(srv.rss_mb() or 0)
            if muestras[-1] > max_rss_mb: detener.set()
            time.sleep(0.25)

    cpu0, w0, cpu_cli0 = srv.cpu_s(), time.perf_counter(), time.process_time()
    hm = threading.Thread(target=monitor, daemon=True); hm.start()
    hs = [threading.Thread(target=cliente, args=(i,), daemon=True) for i in range(clientes)]
    for h in hs: h.start()
    for h in hs: h.join()
    detener.set(); hm.join()
    pared = time.perf_counter() - w0
    cpu = srv.cpu_s() - cpu0
    despues = resumen_metricas(status(srv.puerto))
    n = len(lat); ok = codigos.get('200', 0)
    return dict(clientes=clientes, duracion_s=round(pared, 2), solicitudes=n, completadas_200=ok, fallidas=n - ok,
                codigos=dict(codigos), lat_min_ms=round(min(lat) * 1e3, 1) if lat else None,
                lat_media_ms=round(sum(lat) / n * 1e3, 1) if n else None, lat_max_ms=round(max(lat) * 1e3, 1) if lat else None,
                p50_ms=round(pct(lat, 50) * 1e3, 1) if lat else None, p95_ms=round(pct(lat, 95) * 1e3, 1) if lat else None,
                p99_ms=round(pct(lat, 99) * 1e3, 1) if lat else None, rps=round(n / pared, 1) if pared else None,
                rss_max_mb=round(max(muestras), 1) if muestras else None, rss_fin_mb=round(srv.rss_mb() or 0, 1),
                cpu_servidor_pct=round(100 * cpu / pared, 1), cpu_cliente_pct=round(100 * (time.process_time() - cpu_cli0) / pared, 1),
                hilos_servidor_fin=srv.hilos(), bytes_red_medio=round(sum(bytes_red) / n) if n else None,
                bytes_json_medio=round(sum(bytes_json) / n) if n else None, bytes_red_max=max(bytes_red) if n else None,
                abortado_por_memoria=bool(muestras and max(muestras) > max_rss_mb),
                delta={k: despues[k] - antes[k] for k in antes})


def precalentar(srv, modo):
    """Calienta los bloques que usan los escenarios (histórico por defecto + 6 ventanas) y la parte vivo si existe."""
    t0 = time.perf_counter()
    r = pedir(srv.puerto, 'POST', '/api/meteo/puntos', dict(mode=modo, forecast_hours=24, points=[dict(id='a', latitude=-9.53, longitude=-77.53)]))
    return dict(primera=r[0], segundos=round(time.perf_counter() - t0, 2))


def precalentar_ventanas(srv):
    out = []
    for ini in INICIOS_VENTANAS:
        t0 = time.perf_counter()
        st = pedir(srv.puerto, 'POST', '/api/meteo/puntos', dict(mode='historico', forecast_hours=72, start_time=ini.strftime('%Y-%m-%dT%H:00:00Z'),
                                                                points=[dict(id='a', latitude=-9.53, longitude=-77.53)]))[0]
        out.append(dict(inicio=ini.isoformat(), http=st, segundos=round(time.perf_counter() - t0, 2)))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Compresión (en proceso): tamaño y CPU de gzip por respuesta real
# ---------------------------------------------------------------------------------------------------------------
def medir_compresion(modo='historico', niveles=(1, 6, 9), repeticiones=5):
    for p in (str(ROOT), str(APP)):
        if p not in sys.path: sys.path.insert(0, p)
    os.chdir(APP)
    from urllib.parse import parse_qs
    import weather.api as A
    import senderismo
    casos = {
        'status': lambda: A.estado_meteo(),
        'puntos_1x24': lambda: A.pronostico_puntos(dict(mode=modo, forecast_hours=24, points=[dict(id='a', latitude=-9.53, longitude=-77.53)])),
        'puntos_100x72': lambda: A.pronostico_puntos(cuerpo_100_puntos(modo)),
        'grid_ia_t': lambda: A.grid_meteo(parse_qs('variable=temperature_c&source=ia&mode=' + modo)),
        'grid_gfs_t': lambda: A.grid_meteo(parse_qs('variable=temperature_c&source=gfs&mode=' + modo)),
        'sectores_10x24': lambda: A.sectores_meteo(dict(mode=modo, forecast_hours=24, include_cells=False,
                                                        sectors=[dict(id=f's{i}', geometry=poligono(random.Random(i))) for i in range(10)])),
        'sectores_50x72_celdas': lambda: A.sectores_meteo(cuerpo_50_sectores(modo, True)),
        'sectores_50x72_sin_celdas': lambda: A.sectores_meteo(cuerpo_50_sectores(modo, False)),
        'pronostico_ruta': lambda: senderismo.route_forecast('laguna69', modo),
    }
    out = {}
    for nombre, fn in casos.items():
        obj = fn()
        t0 = time.perf_counter()
        for _ in range(repeticiones): datos = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        ser = (time.perf_counter() - t0) / repeticiones
        fila = dict(json_bytes=len(datos), serializar_ms=round(ser * 1e3, 2))
        for nv in niveles:
            t0 = time.perf_counter()
            for _ in range(repeticiones): z = gzip.compress(datos, compresslevel=nv, mtime=0)
            fila[f'gzip{nv}_bytes'] = len(z); fila[f'gzip{nv}_ms'] = round((time.perf_counter() - t0) / repeticiones * 1e3, 2)
            fila[f'gzip{nv}_ratio'] = round(len(z) / len(datos), 3)
            assert gzip.decompress(z) == datos
        out[nombre] = fila
        print(nombre, fila, flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------------
def tabla(filas):
    cab = ['escenario', 'clientes', 'solicitudes', 'fallidas', 'rps', 'p50_ms', 'p95_ms', 'p99_ms', 'lat_max_ms',
           'rss_max_mb', 'cpu_servidor_pct', 'bytes_red_medio', 'inferencias', 'descargas']
    print('| ' + ' | '.join(cab) + ' |'); print('|' + '---|' * len(cab))
    for f in filas:
        d = f['delta']
        print('| ' + ' | '.join(str(x) for x in [f['escenario'], f['clientes'], f['solicitudes'], f['fallidas'], f['rps'], f['p50_ms'],
                                               f['p95_ms'], f['p99_ms'], f['lat_max_ms'], f['rss_max_mb'], f['cpu_servidor_pct'],
                                               f['bytes_red_medio'], d['inferencias'], d['descargas']]) + ' |')


def entorno():
    import platform
    info = dict(python=platform.python_version(), cpus=os.cpu_count(), plataforma=platform.platform(), fecha_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    try:
        info['cpu'] = next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
        info['mem_total_mb'] = int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemTotal'))) // 1024
    except (OSError, StopIteration): pass
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--servir', type=int, help=argparse.SUPPRESS)
    ap.add_argument('--simulado', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--demora', type=float, default=2.0, help='Segundos de la descarga simulada (modo frío).')
    ap.add_argument('--escenarios', default='status,puntos,grid,sectores,mixto')
    ap.add_argument('--clientes', default='1,10,25,50,100')
    ap.add_argument('--duracion', type=float, default=10.0, help='Segundos por nivel.')
    ap.add_argument('--modo', default='historico', choices=('historico', 'vivo'), help='Modo de datos de los escenarios calientes.')
    ap.add_argument('--gzip', action='store_true', help='Los clientes envían Accept-Encoding: gzip.')
    ap.add_argument('--max-rss-mb', type=float, default=8000, help='Detiene el nivel si el servidor supera este RSS.')
    ap.add_argument('--compresion', action='store_true', help='Mide tamaño y CPU de gzip en proceso y termina.')
    ap.add_argument('--salida', default='carga_resultados.json')
    ap.add_argument('--env-servidor', default='', help='Variables para el servidor, p. ej. ANDESGUARD_GZIP_LEVEL=1,ANDESGUARD_BLOCKS_IN_MEMORY=8')
    a = ap.parse_args()
    if a.servir: return servir(a.servir, a.simulado, a.demora)
    if a.compresion:
        res = dict(entorno=entorno(), compresion=medir_compresion(a.modo))
        Path(a.salida).write_text(json.dumps(res, indent=1, ensure_ascii=False)); return
    clientes = [int(x) for x in a.clientes.split(',')]
    res = dict(entorno=entorno(), parametros=vars(a), niveles=[])
    calientes = [e for e in a.escenarios.split(',') if e != 'frio']
    extra = dict(x.split('=', 1) for x in a.env_servidor.split(',') if x)
    if calientes:
        srv = Servidor(extra_env=extra)
        try:
            res['precalentamiento'] = precalentar(srv, a.modo)
            if 'ventanas' in calientes: res['precalentamiento_ventanas'] = precalentar_ventanas(srv)
            res['rss_tras_precalentar_mb'] = round(srv.rss_mb(), 1)
            for e in calientes:
                for n in clientes:
                    f = nivel(srv, ESCENARIOS[e], a.modo, n, a.duracion, a.gzip, max_rss_mb=a.max_rss_mb)
                    f.update(escenario=e, gzip=a.gzip); res['niveles'].append(f)
                    print(json.dumps(f, ensure_ascii=False), flush=True)
                    if f['abortado_por_memoria'] or f['fallidas'] > 0.05 * max(1, f['solicitudes']):
                        print(f'Deteniendo {e}: memoria o errores', flush=True); break
            res['rss_pico_servidor_mb'] = round(srv.hwm_mb(), 1)
        finally:
            srv.cerrar()
    if 'frio' in a.escenarios.split(','):
        for n in clientes:                     # servidor nuevo y caché vacía por nivel: todos piden a la vez el mismo bloque
            srv = Servidor(simulado=True, demora_s=a.demora, extra_env=extra)
            try:
                f = nivel(srv, gen_frio, 'vivo', n, a.duracion, a.gzip, simultaneo=True, max_rss_mb=a.max_rss_mb)
                f.update(escenario='frio_mismo_bloque', gzip=a.gzip, rss_pico_mb=round(srv.hwm_mb(), 1)); res['niveles'].append(f)
                print(json.dumps(f, ensure_ascii=False), flush=True)
            finally:
                srv.cerrar()
    Path(a.salida).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    tabla(res['niveles'])


if __name__ == '__main__':
    main()
