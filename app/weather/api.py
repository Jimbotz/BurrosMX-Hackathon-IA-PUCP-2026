"""Endpoints /api/meteo/* de la fase 3: estado del servicio y pronóstico por coordenadas.

  GET  /api/meteo/status   estado del modelo, del GFS en caché y del proveedor. Nunca descarga ni ejecuta el modelo.
  POST /api/meteo/puntos   series horarias IA (3 km) y GFS (0,25° nativo) para varios puntos con UNA sola consulta al
                           campo meteorológico compartido (mismo bloque de predicción que Senda y QuemaSegura).

Sin framework web: `atender(handler, metodo, url)` recibe el BaseHTTPRequestHandler de app/senderismo.py.
Contratos completos en docs/WEATHER_API.md.
"""
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .forecast import ServicioNoDisponible, desde_stamp, iso, servicio, stamp
from .inference import contexto_completo, horas_absolutas
from .openmeteo import ProveedorNoDisponible
from . import spatial as S

LOG = logging.getLogger(__name__)

MODOS = ('vivo', 'historico')
RESOLUCION_IA_KM = 3
RESOLUCION_GFS_DEG = 0.25
RESOLUCION_GFS_KM = 27            # aproximada a 9° S (0,25° ≈ 27,8 km en latitud, ≈ 27,4 km en longitud)
HORAS_POR_DEFECTO = 24
LARGO_MAX_ID = 64
# Inicio por defecto del modo histórico: 15 jul 2024 00:00 hora de Perú (= senderismo.ARCHIVE) -> comparte bloque con Senda
INICIO_HISTORICO = datetime(2024, 7, 15, 5, tzinfo=timezone.utc)
CAMPOS_SOLICITUD = {'mode', 'points', 'forecast_hours', 'start_time'}
CAMPOS_PUNTO = {'id', 'latitude', 'longitude'}
METODO_ESPACIAL = {
    'ia': 'Celda más cercana de la grilla de 3 km del modelo (70×35, WRF/DEM), sin interpolación. El valor representa '
          'el promedio de una celda de ~3 km × 3 km, no una medición en la coordenada exacta.',
    'gfs': 'Punto más cercano de la grilla GFS nativa de 0,25° (~27 km), sin interpolación; el mismo dato que recibe el '
           'modelo como entrada.',
}
UNIDADES = dict(time='ISO 8601 UTC', temperature_c='°C', humidity_pct='% (humedad relativa)', u_mps='m/s (hacia el este)',
                v_mps='m/s (hacia el norte)', wind_speed_mps='m/s, sqrt(u² + v²)', coordinates='WGS84, grados decimales')


class ErrorSolicitud(Exception):
    def __init__(self, estado, codigo, mensaje, detalles=None, reintentar_en=None):
        super().__init__(mensaje)
        self.estado, self.codigo, self.mensaje, self.detalles, self.reintentar_en = estado, codigo, mensaje, detalles, reintentar_en

    def cuerpo(self):
        out = dict(error=self.mensaje, code=self.codigo)
        if self.detalles: out['details'] = self.detalles
        if self.reintentar_en is not None: out['retry_after_s'] = int(math.ceil(self.reintentar_en))
        return out


def aviso(codigo, mensaje): return dict(code=codigo, message=mensaje)


def iso_hora(s):
    """'YYYYMMDDHH' -> '2026-12-02T18:00:00Z'."""
    return desde_stamp(str(s)).strftime('%Y-%m-%dT%H:00:00Z')


def _corrida_iso(corrida):
    return None if not corrida else {k: iso(v) for k, v in corrida.items()}


def _tramos_validos(t):
    """Rangos [desde, hasta] (ISO) de horas con contexto completo y continuas."""
    v = contexto_completo(t); h = horas_absolutas(t); out, ini = [], None
    for i in range(len(t)):
        seguido = i > 0 and v[i - 1] and h[i] - h[i - 1] == 1
        if v[i] and not seguido: ini = i
        if v[i] and (i == len(t) - 1 or not v[i + 1] or h[i + 1] - h[i] != 1): out.append(dict(start=iso_hora(t[ini]), end=iso_hora(t[i])))
    return out


# =============================================================================================================
# GET /api/meteo/status
# =============================================================================================================
def estado_meteo(srv=None):
    srv = srv or servicio(); cfg = srv.cfg; ahora = srv.reloj(); avisos = []
    hora_actual = datetime.fromtimestamp(ahora, timezone.utc).replace(minute=0, second=0, microsecond=0)

    # ---- modelo (lee el registro y calcula el hash de los archivos; no carga torch) ----
    modelo = dict(available=False, resolution_km=RESOLUCION_IA_KM, grid=dict(rows=70, cols=35, row0='sur', col0='oeste'))
    m = None
    try:
        m = srv.modelo; info = m.info()
        carpeta = getattr(m, 'carpeta', None)
        faltan = [x for x in m.miembros() if not (carpeta / x / 'model.pt').is_file()] if carpeta is not None and hasattr(m, 'miembros') else []
        estatico_ok = (Path(cfg.data_dir) / 'static.npz').is_file()
        modelo.update(available=not faltan and estatico_ok, id=info['id'], model_version=info['version'], loaded=info['cargado'],
                      load_s=info.get('carga_s'), families=info['n_familias'], members=info['n_miembros'],
                      declared_metrics=info.get('metricas_declaradas'))
        if faltan: modelo['missing_weights'] = faltan
        if not estatico_ok: modelo['missing_static'] = True
    except Exception as e:                                       # registro ilegible, pesos ausentes…
        modelo['error'] = str(e); m = None
    if not modelo['available']:
        avisos.append(aviso('model_unavailable', 'El modelo no está disponible: faltan pesos, data/static.npz o el registro.'))

    # ---- GFS vivo guardado (memoria o disco; sin red) ----
    fuente = dict(name='NOAA GFS vía Open-Meteo', provider='open-meteo', open_meteo_model='gfs_global',
                  native_resolution_deg=RESOLUCION_GFS_DEG, approx_resolution_km=RESOLUCION_GFS_KM,
                  grid=dict(rows=17, cols=13, row0='norte', col0='oeste'),
                  altitude_adjustment=not cfg.sin_ajuste_altitud,
                  configuration='por defecto de Open-Meteo (reproduce el GFS oficial del reto)' if not cfg.sin_ajuste_altitud
                  else 'elevation=nan, cell_selection=nearest')
    vivo = dict(available=False)
    d = None
    try:
        d = srv.vivo_guardado()
    except Exception as e:
        vivo['error'] = str(e)
    if d is not None:
        edad_h = (ahora - d.descargado) / 3600
        vencido = ahora - d.verificado >= cfg.refresco_h * 3600
        horas = srv.horas_seguidas(d, hora_actual)
        vivo.update(available=True, downloaded_at=iso(d.descargado), verified_at=iso(d.verificado),
                    gfs_run_initialisation=_corrida_iso(d.corrida), first_time=iso_hora(d.t[0]), last_time=iso_hora(d.t[-1]),
                    valid_until=iso(srv.valido_hasta(d, cfg.horizonte_h)), age_hours=round(edad_h, 2),
                    refresh_hours=cfg.refresco_h, needs_refresh=bool(vencido),
                    forecast_hours_available_from_now=horas, max_forecast_hours=cfg.max_horas_puntos)
        if vencido:
            avisos.append(aviso('stale_gfs', f'El GFS guardado tiene {edad_h:.1f} h; la próxima consulta en modo vivo intentará '
                                             'actualizarlo (si el proveedor falla se usará el guardado, marcado stale).'))
        if horas < cfg.max_horas_puntos:
            avisos.append(aviso('incomplete_gfs', f'El GFS guardado cubre {horas} h completas desde la hora actual '
                                                  f'(máximo pedible: {cfg.max_horas_puntos} h).'))
    else:
        avisos.append(aviso('no_live_gfs', 'Aún no hay GFS vivo guardado; la primera consulta en modo vivo lo descargará.'))

    # ---- caché ----
    disco = Path(cfg.cache_dir)
    archivos = sorted(disco.glob('*.npz')) if disco.is_dir() else []
    cache = dict(directory=str(disco), files_on_disk=len(archivos),
                 size_on_disk_mb=round(sum(p.stat().st_size for p in archivos) / 1e6, 2),
                 prediction_blocks_in_memory=len(srv.bloques), live_gfs_saved=d is not None,
                 live_prediction=None, refresh_hours=cfg.refresco_h)
    if d is not None and m is not None:
        try: cache['live_prediction'] = srv.bloque_cacheado(d)          # 'memoria' | 'disco' | None
        except Exception as e: cache['live_prediction_error'] = str(e)

    # ---- proveedor ----
    enfr = srv.cliente.enfriamiento_restante(); err = srv._ultimo_error; cs = dict(srv.cliente.stats)
    estado_prov = 'cooldown' if enfr > 0 else 'error' if err else 'ok' if cs.get('descargas_completas') or cs.get('solicitudes') else 'unknown'
    proveedor = dict(state=estado_prov, cooldown_remaining_s=round(enfr, 1), last_error=err,
                     requests=cs.get('solicitudes', 0), http_429=cs.get('http_429', 0), retries=cs.get('reintentos', 0),
                     full_downloads=cs.get('descargas_completas', 0))
    if enfr > 0: avisos.append(aviso('provider_cooldown', f'Open-Meteo en enfriamiento {enfr:.0f} s tras errores o HTTP 429.'))
    elif err: avisos.append(aviso('provider_error', f"Último error del proveedor: {err.get('error')}"))

    # ---- histórico (test.npz oficial; lectura local) ----
    hist = dict(available=(Path(cfg.data_dir) / 'test.npz').is_file(), source='GFS oficial de la competencia (data/test.npz)')
    if hist['available']:
        try:
            o = srv.datos_oficiales()
            hist.update(first_time=iso_hora(o.t[0]), last_time=iso_hora(o.t[-1]), valid_ranges=_tramos_validos(o.t),
                        default_start=INICIO_HISTORICO.strftime('%Y-%m-%dT%H:00:00Z'))
        except Exception as e:
            hist.update(available=False, error=str(e))
    if not hist['available']: avisos.append(aviso('historical_unavailable', 'Modo histórico no disponible (falta data/test.npz).'))

    vivo_ok = d is not None and not vivo.get('needs_refresh') and vivo.get('forecast_hours_available_from_now', 0) >= HORAS_POR_DEFECTO
    general = 'unavailable' if not modelo['available'] else 'ok' if vivo_ok and estado_prov != 'cooldown' else 'degraded'
    return dict(status=general, generated_at=iso(ahora), model=modelo, source=fuente, live=vivo, cache=cache,
                provider=proveedor, historical=hist,
                limits=dict(max_points=cfg.max_puntos, max_forecast_hours=cfg.max_horas_puntos, max_body_bytes=cfg.max_cuerpo_bytes),
                warnings=avisos)


# =============================================================================================================
# POST /api/meteo/puntos
# =============================================================================================================
def _numero(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _hora_iso(v):
    if not isinstance(v, str): raise ValueError
    dt = datetime.fromisoformat(v.replace('Z', '+00:00'))
    if dt.tzinfo is None or dt.minute or dt.second or dt.microsecond: raise ValueError
    return dt.astimezone(timezone.utc)


def validar_puntos(body, cfg):
    """Valida el cuerpo y devuelve (modo, horas, inicio|None, puntos, avisos). Junta todos los errores en `details`."""
    if not isinstance(body, dict):
        raise ErrorSolicitud(400, 'invalid_body', 'El cuerpo debe ser un objeto JSON.')
    det, avisos = [], []
    extra = sorted(set(body) - CAMPOS_SOLICITUD)
    if extra: avisos.append(aviso('unknown_fields', f"Campos ignorados: {', '.join(extra)}."))

    modo = body.get('mode', 'vivo')
    if modo not in MODOS: det.append(dict(field='mode', message=f"Debe ser uno de {', '.join(MODOS)}."))

    horas = body.get('forecast_hours', HORAS_POR_DEFECTO)
    if not (isinstance(horas, int) and not isinstance(horas, bool)) or not 1 <= horas <= cfg.max_horas_puntos:
        det.append(dict(field='forecast_hours', message=f'Debe ser un entero entre 1 y {cfg.max_horas_puntos}.'))

    inicio = None
    if 'start_time' in body:
        if modo == 'vivo':
            det.append(dict(field='start_time', message='Solo se admite en modo historico; el modo vivo empieza en la hora UTC actual.'))
        else:
            try: inicio = _hora_iso(body['start_time'])
            except (ValueError, TypeError):
                det.append(dict(field='start_time', message="Hora ISO 8601 con zona y en punto, p. ej. '2024-07-15T05:00:00Z'."))

    pts = body.get('points')
    if pts is None: det.append(dict(field='points', message='Campo obligatorio.'))
    elif not isinstance(pts, list) or not pts: det.append(dict(field='points', message='Debe ser una lista no vacía.'))
    elif len(pts) > cfg.max_puntos: det.append(dict(field='points', message=f'Máximo {cfg.max_puntos} puntos por solicitud.'))
    else:
        vistos = {}
        for k, p in enumerate(pts):
            f = f'points[{k}]'
            if not isinstance(p, dict): det.append(dict(field=f, message='Debe ser un objeto.')); continue
            for c in sorted(CAMPOS_PUNTO - set(p)): det.append(dict(field=f'{f}.{c}', message='Campo obligatorio.'))
            if 'id' in p:
                i = p['id']
                if not ((isinstance(i, str) and 0 < len(i.strip()) and len(i) <= LARGO_MAX_ID) or (isinstance(i, int) and not isinstance(i, bool))):
                    det.append(dict(field=f'{f}.id', message=f'Texto no vacío (máx. {LARGO_MAX_ID} caracteres) o entero.'))
                elif i in vistos:
                    det.append(dict(field=f'{f}.id', message=f'Identificador duplicado (también en points[{vistos[i]}]).'))
                else: vistos[i] = k
            for c, lim in (('latitude', 90), ('longitude', 180)):
                if c in p and not (_numero(p[c]) and math.isfinite(p[c]) and -lim <= p[c] <= lim):
                    det.append(dict(field=f'{f}.{c}', message=f'Número en grados decimales WGS84 entre −{lim} y {lim}.'))
    if det: raise ErrorSolicitud(400, 'invalid_request', 'Solicitud inválida.', det)
    return modo, horas, inicio, [dict(id=p['id'], latitude=float(p['latitude']), longitude=float(p['longitude'])) for p in pts], avisos


def _ubicar(p):
    """Celdas IA y GFS de un punto, con sus coordenadas, altura y distancia; None fuera de cobertura."""
    la, lo = S.ejes_ia(); gla, glo = S.ejes_gfs()
    from .inference import estatico
    lat, lon = p['latitude'], p['longitude']
    ia, gfs = S.celda_ia(lat, lon), S.celda_gfs(lat, lon)
    ci = None if ia is None else dict(row=ia[0], col=ia[1], latitude=round(float(la[ia[0]]), 4), longitude=round(float(lo[ia[1]]), 4),
                                      elevation_m=round(float(estatico()['dem'][ia]), 1),
                                      distance_km=round(S.distancia_km(lat, lon, la[ia[0]], lo[ia[1]]), 2))
    cg = None if gfs is None else dict(row=gfs[0], col=gfs[1], latitude=float(gla[gfs[0]]), longitude=float(glo[gfs[1]]),
                                       distance_km=round(S.distancia_km(lat, lon, gla[gfs[0]], glo[gfs[1]]), 2))
    return ia, gfs, ci, cg


def _variables(v):
    """(H, n, 4) en RH %, T K, U, V -> dicts con las variables del contrato (null si no es finito)."""
    rh, t, u, w = v[..., 0], v[..., 1] - 273.15, v[..., 2], v[..., 3]
    ws = np.hypot(u, w)
    campos = dict(temperature_c=t, humidity_pct=rh, u_mps=u, v_mps=w, wind_speed_mps=ws)
    return {k: np.round(a.astype('float64'), 2) for k, a in campos.items()}


def _a_json(a, h, j):
    x = a[h, j]
    return float(x) if math.isfinite(x) else None


def _serie(vars_, h, j):
    out = {k: _a_json(a, h, j) for k, a in vars_.items()}
    return out, any(x is None for x in out.values())


def pronostico_puntos(body, srv=None):
    srv = srv or servicio(); cfg = srv.cfg
    modo, horas, inicio, pts, avisos = validar_puntos(body, cfg)

    if modo == 'historico':
        if not (Path(cfg.data_dir) / 'test.npz').is_file():
            raise ErrorSolicitud(503, 'historical_unavailable', 'Modo histórico no disponible: falta data/test.npz de la competencia.')
        inicio = inicio or INICIO_HISTORICO
        o = srv.datos_oficiales()
        if srv.horas_seguidas(o, inicio) < horas:
            raise ErrorSolicitud(400, 'start_time_out_of_range',
                                 f'El GFS oficial no tiene {horas} h seguidas con contexto completo desde {inicio:%Y-%m-%dT%H:00:00Z}.',
                                 [dict(field='start_time', message='Rangos válidos (inicio y fin incluidos)', valid_ranges=_tramos_validos(o.t))])
    else:
        inicio = datetime.fromtimestamp(srv.reloj(), timezone.utc).replace(minute=0, second=0, microsecond=0)

    try:
        ubic = [_ubicar(p) for p in pts]                                # carga static.npz antes de cualquier inferencia
        # Mismo bloque que Senda/QuemaSegura: vivo = toda la descarga; histórico = días alrededor de una ventana de 72 h
        b = srv.bloque(modo, inicio, max(horas, cfg.horizonte_h) if modo == 'historico' else horas)
        idx = b.indices(inicio, horas)
    except ServicioNoDisponible as e:
        causa = e.__cause__
        if isinstance(causa, ProveedorNoDisponible) or srv.cliente.enfriamiento_restante() > 0:
            espera = getattr(causa, 'reintentar_en', 0) or srv.cliente.enfriamiento_restante() or None
            raise ErrorSolicitud(503, 'provider_unavailable', str(e), reintentar_en=espera) from e
        raise ErrorSolicitud(503, 'forecast_unavailable', str(e)) from e
    except (FileNotFoundError, KeyError) as e:
        raise ErrorSolicitud(503, 'model_unavailable', f'El modelo no está disponible: {e}') from e

    tiempos = [iso_hora(s) for s in b.t[idx]]
    ia_i = [k for k, u in enumerate(ubic) if u[0] is not None]
    gf_i = [k for k, u in enumerate(ubic) if u[1] is not None]
    # Una extracción vectorizada para todos los puntos (no hay inferencias por coordenada)
    ia = _variables(b.ia[idx][:, [ubic[k][0][0] for k in ia_i], [ubic[k][0][1] for k in ia_i], :]) if ia_i else None
    gf = _variables(b.gfs[idx][:, [ubic[k][1][0] for k in gf_i], [ubic[k][1][1] for k in gf_i], :]) if gf_i else None
    col_ia, col_gf = {k: n for n, k in enumerate(ia_i)}, {k: n for n, k in enumerate(gf_i)}

    salida = []
    for k, (p, (cia, cgf, info_ia, info_gf)) in enumerate(zip(pts, ubic)):
        av = []
        if cia is None:
            av.append(aviso('outside_model_domain', 'Fuera del dominio de 3 km del modelo: ia = null.'))
        if cgf is None:
            av.append(aviso('outside_gfs_domain', 'Fuera de la grilla GFS descargada: gfs = null.'))
        serie, faltan = [], False
        for h, tm in enumerate(tiempos):
            e = dict(time=tm, ia=None, gfs=None)
            if cia is not None: e['ia'], f1 = _serie(ia, h, col_ia[k]); faltan |= f1
            if cgf is not None: e['gfs'], f2 = _serie(gf, h, col_gf[k]); faltan |= f2
            serie.append(e)
        if faltan: av.append(aviso('missing_values', 'Algunos valores no son finitos y se devuelven como null.'))
        salida.append(dict(id=p['id'], latitude=p['latitude'], longitude=p['longitude'],
                           coverage=dict(ia=cia is not None, gfs=cgf is not None), cells=dict(ia=info_ia, gfs=info_gf),
                           warnings=av, series=serie))

    if b.stale: avisos.append(aviso('stale_data', b.aviso or 'Pronóstico calculado con un GFS guardado anterior.'))
    if not ia_i: avisos.append(aviso('no_points_in_model_domain', 'Ningún punto cae dentro del dominio de 3 km del modelo.'))
    tipo = 'historico' if modo == 'historico' else ('pronostico_guardado' if b.stale else 'pronostico_vivo')
    meta = dict(mode=modo, source=b.fuente, model_version=b.model_version, resolution_km=RESOLUCION_IA_KM,
                generated_at=iso(b.generado), stale=bool(b.stale),
                data_kind=tipo, start_time=tiempos[0], end_time=tiempos[-1], forecast_hours=horas, points=len(pts),
                gfs=dict(source=b.fuente, native_resolution_deg=RESOLUCION_GFS_DEG, approx_resolution_km=RESOLUCION_GFS_KM,
                         interpolated=False, downloaded_at=iso(b.descargado), run_initialisation=_corrida_iso(b.corrida)),
                spatial_method=METODO_ESPACIAL, units=UNIDADES, notice=b.aviso, warnings=avisos)
    return dict(meta=meta, points=salida)


# =============================================================================================================
# HTTP
# =============================================================================================================
def leer_json(handler, maximo):
    largo = handler.headers.get('Content-Length')
    if largo is None: raise ErrorSolicitud(411, 'length_required', 'Falta el encabezado Content-Length.')
    try: n = int(largo)
    except ValueError: raise ErrorSolicitud(400, 'invalid_body', 'Content-Length inválido.') from None
    if n < 0: raise ErrorSolicitud(400, 'invalid_body', 'Content-Length inválido.')
    if n > maximo:
        handler.close_connection = True
        raise ErrorSolicitud(413, 'body_too_large', f'El cuerpo supera {maximo} bytes.')
    crudo = handler.rfile.read(n)

    def rechazar(c): raise ValueError(f'{c} no es JSON válido')
    try:
        return json.loads(crudo.decode('utf-8'), parse_constant=rechazar)
    except (UnicodeDecodeError, ValueError) as e:
        raise ErrorSolicitud(400, 'invalid_json', f'JSON inválido: {e}') from None


def responder(handler, estado, obj, encabezados=None):
    datos = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    handler.send_response(estado)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(datos)))
    handler.send_header('Cache-Control', 'no-store')
    for k, v in (encabezados or {}).items(): handler.send_header(k, v)
    handler.end_headers()
    try: handler.wfile.write(datos)
    except (BrokenPipeError, ConnectionResetError): pass


RUTAS = {'/api/meteo/status': ('GET', lambda h: estado_meteo()),
         '/api/meteo/puntos': ('POST', lambda h: pronostico_puntos(leer_json(h, servicio().cfg.max_cuerpo_bytes)))}


def atender(handler, metodo, url):
    """Despacha /api/meteo/* y responde siempre JSON (también los errores)."""
    ruta = url.path.rstrip('/') or url.path
    try:
        if ruta not in RUTAS:
            raise ErrorSolicitud(404, 'not_found', 'Endpoint meteorológico desconocido.')
        permitido, fn = RUTAS[ruta]
        if metodo != permitido:
            e = ErrorSolicitud(405, 'method_not_allowed', f'Usa {permitido} en {ruta}.')
            return responder(handler, 405, e.cuerpo(), {'Allow': permitido})
        return responder(handler, 200, fn(handler))
    except ErrorSolicitud as e:
        enc = {'Retry-After': str(int(math.ceil(e.reintentar_en)))} if e.reintentar_en else None
        if e.estado >= 500: LOG.warning('%s %s -> %d %s: %s', metodo, ruta, e.estado, e.codigo, e.mensaje)
        return responder(handler, e.estado, e.cuerpo(), enc)
    except (BrokenPipeError, ConnectionResetError):
        pass
    except Exception:
        LOG.exception('Error inesperado en %s %s', metodo, ruta)
        return responder(handler, 500, dict(error='Error interno del servicio meteorológico.', code='internal_error'))
