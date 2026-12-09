"""Endpoints /api/meteo/* de la fase 3: estado del servicio y pronóstico por coordenadas.

  GET  /api/meteo/status   estado del modelo, del GFS en caché y del proveedor. Nunca descarga ni ejecuta el modelo.
  POST /api/meteo/puntos   series horarias IA (3 km) y GFS (0,25° nativo) para varios puntos con UNA sola consulta al
                           campo meteorológico compartido (mismo bloque de predicción que Senda y QuemaSegura).

Sin framework web: `atender(handler, metodo, url)` recibe el BaseHTTPRequestHandler de app/senderismo.py.
Contratos completos en docs/WEATHER_API.md.
"""
import gzip
import json
import logging
import math
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np

from .forecast import ModeloNoDisponible, ServicioNoDisponible, desde_stamp, iso, ruta_publica, sanear, servicio, stamp
from .inference import contexto_completo, horas_absolutas
from .openmeteo import ProveedorNoDisponible
from . import init53 as I53, spatial as S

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
        faltan = m.faltantes() if hasattr(m, 'faltantes') else []
        estatico_ok = (Path(cfg.data_dir) / 'static.npz').is_file()
        val = info.get('validacion') or {}
        modelo.update(available=not faltan and estatico_ok, id=info['id'], name=info.get('nombre', info['id']),
                      status=info.get('estado'), model_version=info['version'], weights_fingerprint=info.get('version_pesos'),
                      loaded=info['cargado'], load_s=info.get('carga_s'), families=info['n_familias'], members=info['n_miembros'],
                      adapters=info.get('adaptadores'), combination=info.get('combinacion'),
                      # Métricas SOLO si se verificaron para este mismo modelo; las de otros ensambles van aparte y rotuladas
                      verified_metrics=info.get('metricas_verificadas'), validation_status=val.get('estado'),
                      kaggle_submission=(info.get('kaggle') or {}).get('submission'),
                      historical_reference=info.get('referencia_historica'),
                      # OBSOLETO desde la fase 6B: se mantiene (siempre null) por compatibilidad del contrato. Antes atribuía
                      # al modelo activo métricas del ensamble R13 de 36 miembros. Usar verified_metrics/historical_reference.
                      declared_metrics=None,
                      fallback=dict(used=True, requested=info['respaldo_de']['solicitado'], reason=info['respaldo_de']['motivo'])
                      if info.get('respaldo_de') else dict(used=False))
        if info.get('respaldo_de'):
            avisos.append(aviso('model_fallback', f"Se está usando el modelo de respaldo {info['id']} porque "
                                                  f"{info['respaldo_de']['solicitado']} fue rechazado."))
        if faltan: modelo['missing_weights'] = faltan
        if not estatico_ok: modelo['missing_static'] = True
    except Exception as e:                                       # registro ilegible, pesos ausentes…
        modelo['error'] = sanear(e, cfg); m = None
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
        vivo['error'] = sanear(e, cfg)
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
    tam = 0
    for p in archivos:
        try: tam += p.stat().st_size
        except OSError: pass                                     # borrado entre el listado y el stat
    ds, mant = srv.disco.stats, srv.disco.ultimo_mantenimiento
    max_bytes = cfg.cache_max_mb * 2 ** 20
    cache = dict(directory=ruta_publica(disco), files_on_disk=len(archivos),
                 size_on_disk_mb=round(tam / 1e6, 2),
                 prediction_blocks_in_memory=len(srv.bloques), live_gfs_saved=d is not None,
                 live_prediction=None, refresh_hours=cfg.refresco_h,
                 policy=dict(max_size_mb=cfg.cache_max_mb, retention_days=cfg.cache_retencion_dias,
                             tmp_max_age_s=cfg.cache_tmp_edad_s, obsolete_grace_s=cfg.cache_gracia_s,
                             maintenance_interval_s=cfg.cache_intervalo_s),
                 usage_pct=round(100 * tam / max_bytes, 1) if max_bytes > 0 else None,
                 disk_io=dict(reads=ds.get('lecturas', 0), writes=ds.get('escrituras', 0), write_errors=ds.get('errores_escritura', 0),
                              corrupt_discarded=ds.get('corruptos_descartados', 0)),
                 maintenance=dict(runs=ds.get('mantenimientos', 0), freed_mb_total=round(ds.get('bytes_liberados', 0) / 1e6, 2),
                                  removed_total={k[len('borrados_'):]: v for k, v in ds.items() if k.startswith('borrados_')},
                                  last=None if mant is None else dict(at=iso(mant['at']), removed=mant['removed'],
                                                                      freed_mb=round(mant['freed_bytes'] / 1e6, 2),
                                                                      files_after=mant['files_after'], over_limit=mant['over_limit'],
                                                                      errors=mant['errors'], duration_s=mant['duration_s'])))
    if mant is not None and mant['over_limit']:
        avisos.append(aviso('cache_over_limit', 'La caché supera su tamaño máximo con archivos protegidos o en uso.'))
    if d is not None and m is not None:
        try: cache['live_prediction'] = srv.bloque_cacheado(d)          # 'memoria' | 'disco' | None
        except Exception as e: cache['live_prediction_error'] = sanear(e, cfg)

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
            hist.update(available=False, error=sanear(e, cfg))
    if not hist['available']: avisos.append(aviso('historical_unavailable', 'Modo histórico no disponible (falta data/test.npz).'))

    # ---- INIT53 (modelo de Kaggle): salida archivada de FUSION41 + correctores; sin ejecutar nada aquí ----
    kaggle = dict(id=I53.ID, name=I53.NOMBRE, kaggle_public_score=I53.KAGGLE_PUBLICO, live=False, mode='historico',
                  query='source=ia&mode=historico&model=init53', notice=I53.AVISO,
                  available=hist['available'] and I53.ARCHIVO.is_file())
    if kaggle['available']:
        try: kaggle['times'] = [iso_hora(s) for s in I53.horas()]
        except Exception as e: kaggle.update(available=False, error=sanear(e, cfg))

    vivo_ok = d is not None and not vivo.get('needs_refresh') and vivo.get('forecast_hours_available_from_now', 0) >= HORAS_POR_DEFECTO
    general = 'unavailable' if not modelo['available'] else 'ok' if vivo_ok and estado_prov != 'cooldown' else 'degraded'
    return dict(status=general, generated_at=iso(ahora), model=modelo, source=fuente, live=vivo, cache=cache,
                provider=proveedor, historical=hist, kaggle_model=kaggle,
                limits=dict(max_points=cfg.max_puntos, max_forecast_hours=cfg.max_horas_puntos, max_body_bytes=cfg.max_cuerpo_bytes,
                            max_sectors=cfg.max_sectores, max_vertices_per_sector=cfg.max_vertices_sector,
                            max_vertices_total=cfg.max_vertices_total, max_sectors_body_bytes=cfg.max_cuerpo_sectores_bytes),
                metrics=_metricas(srv, ahora), recent_errors=list(srv.errores)[-10:],
                http=dict(gzip=cfg.gzip_activo, gzip_min_bytes=cfg.gzip_min_bytes, gzip_level=cfg.gzip_nivel,
                          cors='solo los orígenes de ANDESGUARD_CORS_ORIGINS (app Android); la web usa el mismo origen'),
                warnings=avisos)


def _metricas(srv, ahora):
    """Contadores del proceso desde su arranque (se reinician con el servidor)."""
    st = srv.stats
    fuera = st.get('bloque_fuera_de_memoria', 0); disco = st.get('bloque_cache_disco', 0)
    inf, fallidas = st.get('inferencias', 0), st.get('inferencias_fallidas', 0)
    return dict(uptime_s=round(ahora - srv.inicio, 1),
                inferences=inf, failed_inferences=fallidas, hours_inferred=st.get('horas_inferidas', 0),
                inference_seconds_total=st.get('inferencia_s_total', 0), last_inference_seconds=st.get('inferencia_s_ultima'),
                gfs_downloads=st.get('descargas_gfs', 0), last_download_seconds=st.get('descarga_s_ultima'),
                renewals_without_download=st.get('renovaciones_sin_descarga', 0),
                prediction_cache=dict(memory_hits=st.get('bloque_cache_memoria', 0), overlap_hits=st.get('bloque_reutilizado_solapado', 0),
                                      disk_hits=disco, misses=inf + fallidas,
                                      previous_served=st.get('bloque_anterior_servido', 0),
                                      waited_for_inflight=max(0, fuera - disco - inf - fallidas - st.get('bloque_anterior_servido', 0))),
                live_gfs_cache=dict(fresh_hits=st.get('gfs_cache_fresca', 0), stale_served=st.get('gfs_cache_vencida_usada', 0),
                                    stale_while_downloading=st.get('gfs_espera_descarga_agotada', 0)))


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


def _validar_ventana(body, cfg, campos, det):
    """Parte común de /puntos y /sectores: objeto JSON, campos desconocidos, mode, forecast_hours y start_time."""
    if not isinstance(body, dict):
        raise ErrorSolicitud(400, 'invalid_body', 'El cuerpo debe ser un objeto JSON.')
    avisos = []
    extra = sorted(set(body) - campos)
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
    return modo, horas, inicio, avisos


def _validar_id(p, f, vistos, det, lista):
    """id obligatorio: texto no vacío (≤ 64) o entero, único en la lista."""
    i = p['id']
    if not ((isinstance(i, str) and 0 < len(i.strip()) and len(i) <= LARGO_MAX_ID) or (isinstance(i, int) and not isinstance(i, bool))):
        det.append(dict(field=f'{f}.id', message=f'Texto no vacío (máx. {LARGO_MAX_ID} caracteres) o entero.'))
    elif i in vistos:
        det.append(dict(field=f'{f}.id', message=f'Identificador duplicado (también en {lista}[{vistos[i]}]).'))
    else: vistos[i] = int(f[f.index('[') + 1:-1])


def validar_puntos(body, cfg):
    """Valida el cuerpo y devuelve (modo, horas, inicio|None, puntos, avisos). Junta todos los errores en `details`."""
    det = []
    modo, horas, inicio, avisos = _validar_ventana(body, cfg, CAMPOS_SOLICITUD, det)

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
            if 'id' in p: _validar_id(p, f, vistos, det, 'points')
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


def _hora_actual(srv):
    return datetime.fromtimestamp(srv.reloj(), timezone.utc).replace(minute=0, second=0, microsecond=0)


def _historico_disponible(cfg):
    if not (Path(cfg.data_dir) / 'test.npz').is_file():
        raise ErrorSolicitud(503, 'historical_unavailable', 'Modo histórico no disponible: falta data/test.npz de la competencia.')


def _inicio(srv, modo, inicio, horas):
    """Hora inicial de la ventana: vivo = hora UTC actual; histórico = start_time (o el ejemplo) con `horas` válidas."""
    if modo != 'historico': return _hora_actual(srv)
    _historico_disponible(srv.cfg)
    inicio = inicio or INICIO_HISTORICO
    o = srv.datos_oficiales()
    if srv.horas_seguidas(o, inicio) < horas:
        raise ErrorSolicitud(400, 'start_time_out_of_range',
                             f'El GFS oficial no tiene {horas} h seguidas con contexto completo desde {inicio:%Y-%m-%dT%H:00:00Z}.',
                             [dict(field='start_time', message='Rangos válidos (inicio y fin incluidos)', valid_ranges=_tramos_validos(o.t))])
    return inicio


@contextmanager
def _errores_servicio(srv):
    """Traduce los errores del servicio a respuestas HTTP coherentes en todos los endpoints."""
    try:
        yield
    except ServicioNoDisponible as e:
        causa = e.__cause__
        if isinstance(causa, ProveedorNoDisponible) or srv.cliente.enfriamiento_restante() > 0:
            espera = getattr(causa, 'reintentar_en', 0) or srv.cliente.enfriamiento_restante() or None
            raise ErrorSolicitud(503, 'provider_unavailable', str(e), reintentar_en=espera) from e
        raise ErrorSolicitud(503, 'forecast_unavailable', str(e)) from e
    except ModeloNoDisponible as e:
        raise ErrorSolicitud(503, 'model_unavailable', str(e)) from e
    except (FileNotFoundError, KeyError) as e:
        raise ErrorSolicitud(503, 'model_unavailable', f'El modelo no está disponible: {sanear(e, srv.cfg)}') from e


def _campo(srv, modo, inicio, horas):
    """(bloque, índices) del campo compartido. Mismo bloque que Senda/QuemaSegura/puntos/grid/sectores:
    vivo = toda la descarga; histórico = días alrededor de una ventana de 72 h (o más si se piden más horas)."""
    b = srv.bloque(modo, inicio, max(horas, srv.cfg.horizonte_h) if modo == 'historico' else horas)
    return b, b.indices(inicio, horas)


def _tipo_dato(modo, stale):
    return 'historico' if modo == 'historico' else ('pronostico_guardado' if stale else 'pronostico_vivo')


def pronostico_puntos(body, srv=None):
    srv = srv or servicio(); cfg = srv.cfg
    modo, horas, inicio, pts, avisos = validar_puntos(body, cfg)
    inicio = _inicio(srv, modo, inicio, horas)
    with _errores_servicio(srv):
        ubic = [_ubicar(p) for p in pts]                                # carga static.npz antes de cualquier inferencia
        b, idx = _campo(srv, modo, inicio, horas)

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
    tipo = _tipo_dato(modo, b.stale)
    meta = dict(mode=modo, source=b.fuente, model_version=b.model_version, resolution_km=RESOLUCION_IA_KM,
                generated_at=iso(b.generado), stale=bool(b.stale),
                data_kind=tipo, start_time=tiempos[0], end_time=tiempos[-1], forecast_hours=horas, points=len(pts),
                gfs=dict(source=b.fuente, native_resolution_deg=RESOLUCION_GFS_DEG, approx_resolution_km=RESOLUCION_GFS_KM,
                         interpolated=False, downloaded_at=iso(b.descargado), run_initialisation=_corrida_iso(b.corrida)),
                spatial_method=METODO_ESPACIAL, units=UNIDADES, notice=b.aviso, warnings=avisos)
    return dict(meta=meta, points=salida)


# =============================================================================================================
# GET /api/meteo/grid
# =============================================================================================================
VARIABLES_GRID = ('temperature_c', 'humidity_pct', 'u_mps', 'v_mps', 'wind_speed_mps')
FUENTES_GRID = ('ia', 'gfs')
PARAMS_GRID = {'variable', 'time', 'source', 'mode', 'model'}


def validar_grid(qs):
    """Parámetros de consulta (dict de listas, como parse_qs) -> (variable, source, mode, time|None, avisos, model|None)."""
    det, avisos = [], []
    extra = sorted(set(qs) - PARAMS_GRID)
    if extra: avisos.append(aviso('unknown_fields', f"Parámetros ignorados: {', '.join(extra)}."))

    def uno(k, defecto):
        v = qs.get(k)
        if not v: return defecto
        if len(v) > 1: det.append(dict(field=k, message='Se indicó más de una vez.'))
        return v[0]
    variable = uno('variable', None)
    if variable is None: det.append(dict(field='variable', message=f"Parámetro obligatorio: {', '.join(VARIABLES_GRID)}."))
    elif variable not in VARIABLES_GRID: det.append(dict(field='variable', message=f"Debe ser una de {', '.join(VARIABLES_GRID)}."))
    fuente = uno('source', 'ia')
    if fuente not in FUENTES_GRID: det.append(dict(field='source', message="Debe ser 'ia' o 'gfs'."))
    modo = uno('mode', 'vivo')
    if modo not in MODOS: det.append(dict(field='mode', message=f"Debe ser uno de {', '.join(MODOS)}."))
    hora = uno('time', None)
    if hora is not None:
        try: hora = _hora_iso(hora)
        except (ValueError, TypeError):
            det.append(dict(field='time', message="Hora ISO 8601 con zona y en punto, p. ej. '2026-12-03T12:00:00Z'."))
    modelo = uno('model', None)
    if modelo is not None and (modelo != I53.ID or fuente != 'ia' or modo != 'historico'):
        det.append(dict(field='model', message=f"Solo '{I53.ID}', con source=ia y mode=historico (modelo de Kaggle, 15 jul 2024)."))
    if det: raise ErrorSolicitud(400, 'invalid_request', 'Solicitud inválida.', det)
    return variable, fuente, modo, hora, avisos, modelo


def _tramos(t, valido):
    """Rangos ISO de horas consecutivas marcadas como válidas."""
    h = horas_absolutas(t); out, ini = [], None
    for i in range(len(t)):
        if valido[i] and (i == 0 or not valido[i - 1] or h[i] - h[i - 1] != 1): ini = i
        if valido[i] and (i == len(t) - 1 or not valido[i + 1] or h[i + 1] - h[i] != 1):
            out.append(dict(start=iso_hora(t[ini]), end=iso_hora(t[i])))
    return out


def _indice_hora(t, valido, hora, que):
    s = stamp(hora); pos = np.where(t == s)[0]
    if not len(pos) or not valido[pos[0]]:
        raise ErrorSolicitud(400, 'time_out_of_range', f'No hay {que} para {hora:%Y-%m-%dT%H:00:00Z}.',
                             [dict(field='time', message='Horas disponibles (inicio y fin incluidos)', valid_ranges=_tramos(t, valido))])
    return int(pos[0])


def _matriz(v):
    """2D -> lista de filas con null para valores no finitos."""
    return [[float(x) if math.isfinite(x) else None for x in fila] for fila in v.tolist()]


def grid_meteo(qs, srv=None):
    srv = srv or servicio(); cfg = srv.cfg
    variable, fuente, modo, hora, avisos, modelo = validar_grid(qs)
    ahora = _hora_actual(srv)
    with _errores_servicio(srv):
        if modo == 'historico': _historico_disponible(cfg)
        hora = hora or (ahora if modo == 'vivo' else INICIO_HISTORICO)
        if modelo == I53.ID:
            la, lo = S.ejes_ia()
            try: a = I53.archivo()
            except (OSError, ImportError, ValueError) as e:
                raise ErrorSolicitud(503, 'model_unavailable', f'INIT53 no disponible: {sanear(e, cfg)}') from e
            i = _indice_hora(a['t'], np.ones(len(a['t']), bool), hora, 'salida archivada de INIT53')
            crudo, generado, stale, nota = a['ia'][i], None, False, I53.AVISO
            fuente_datos, version, descargado, corrida, valido_hasta = I53.FUENTE, a['version'], None, None, None
            estado_modelo = 'kaggle'
        elif fuente == 'ia':
            la, lo = S.ejes_ia()
            if modo == 'vivo':
                b = srv.bloque('vivo', ahora, 1)                     # mismo bloque que puntos/Senda (toda la descarga)
            else:
                o = srv.datos_oficiales()
                _indice_hora(o.t, contexto_completo(o.t), hora, 'predicción con contexto GFS completo')
                b = srv.bloque('historico', hora, cfg.horizonte_h, cubrir=1)   # reutiliza cualquier bloque en memoria con esa hora
            i = _indice_hora(b.t, b.valido, hora, 'predicción con contexto GFS completo')
            crudo, generado, stale, nota = b.ia[i], b.generado, b.stale, b.aviso
            fuente_datos, version, descargado, corrida = b.fuente, b.model_version, b.descargado, b.corrida
            estado_modelo = srv.modelo.info().get('estado')
            valido_hasta = srv.valido_hasta(srv.vivo_guardado(), cfg.horizonte_h) if modo == 'vivo' else None
        else:
            la, lo = S.ejes_gfs()
            d = srv.datos_vivo(ahora, 1) if modo == 'vivo' else srv.datos_oficiales()
            i = _indice_hora(d.t, np.ones(len(d.t), bool), hora, 'GFS')
            crudo, generado, stale, nota = d.X[i], None, d.stale, d.aviso
            fuente_datos, version, descargado, corrida = d.fuente, None, d.descargado, d.corrida
            estado_modelo = None
            valido_hasta = None
    valores = _variables(crudo)[variable]                            # misma conversión y redondeo que /puntos
    nulos = int((~np.isfinite(valores)).sum())
    if nulos: avisos.append(aviso('missing_values', f'{nulos} celdas sin valor finito se devuelven como null.'))
    if stale: avisos.append(aviso('stale_data', nota or 'Campo calculado con un GFS guardado anterior.'))
    lead = (desde_stamp(stamp(hora)) - ahora).total_seconds() / 3600 if modo == 'vivo' else None
    if lead is not None and lead < 0:
        avisos.append(aviso('past_time', f'Hora {-lead:.0f} h anterior a la actual: valor del modelo con el GFS vigente, no una observación.'))
    ye, xe = S.bordes(la[::-1] if la[0] > la[-1] else la), S.bordes(lo)
    finitos = valores[np.isfinite(valores)]
    meta = dict(source=fuente, mode=modo, variable=variable, time=iso_hora(stamp(hora)),
                resolution_km=RESOLUCION_IA_KM if fuente == 'ia' else RESOLUCION_GFS_KM, interpolated=False, stale=bool(stale),
                model_version=version, data_kind=_tipo_dato(modo, stale), data_source=fuente_datos, unit=UNIDADES[variable],
                generated_at=iso(generado), gfs_downloaded_at=iso(descargado), gfs_run_initialisation=_corrida_iso(corrida),
                age_hours=None if descargado is None or modo != 'vivo' else round((srv.reloj() - descargado) / 3600, 2),
                valid_until=iso(valido_hasta), lead_hours=None if lead is None else round(lead),
                dimensions=dict(rows=len(la), cols=len(lo)),
                orientation=dict(row0='sur' if la[0] < la[-1] else 'norte', col0='oeste',
                                 values='values[fila][columna]: fila = índice de latitudes, columna = índice de longitudes'),
                native_resolution_deg=RESOLUCION_GFS_DEG if fuente == 'gfs' else None,
                cell_size_deg=dict(lat=round(float(abs(np.diff(la)).mean()), 5), lon=round(float(np.diff(lo).mean()), 5)),
                bounds=dict(west=round(float(xe[0]), 5), south=round(float(ye[0]), 5), east=round(float(xe[-1]), 5), north=round(float(ye[-1]), 5)),
                model_name=I53.NOMBRE if modelo else None, model_status=estado_modelo,
                spatial_method='Salida directa del modelo en su grilla 70×35 de ~3 km, sin remuestreo.' if fuente == 'ia'
                else 'Grilla GFS nativa de 0,25° (~27 km) tal como la recibe el modelo, sin interpolar.',
                value_range=dict(min=float(finitos.min()) if len(finitos) else None, max=float(finitos.max()) if len(finitos) else None),
                notice=nota, warnings=avisos)
    return dict(meta=meta, latitudes=[round(float(x), 4) for x in la], longitudes=[round(float(x), 4) for x in lo], values=_matriz(valores))


# =============================================================================================================
# POST /api/meteo/sectores
# =============================================================================================================
CAMPOS_SECTORES = {'mode', 'sectors', 'forecast_hours', 'start_time', 'include_cells'}
CAMPOS_SECTOR = {'id', 'geometry'}
AVISO_SEGURIDAD = ('Resumen del campo meteorológico modelado a 3 km. No certifica que una zona sea segura para operaciones de '
                   'búsqueda o rescate: no incluye rachas, precipitación, visibilidad, avalanchas ni condiciones locales.')
METODO_SECTORES = dict(
    membership='Intersección geométrica: una celda pertenece al sector si su rectángulo (bordes a mitad de camino entre centros) '
               'se superpone con el polígono, aunque su centro quede fuera.',
    weighting='Media ponderada por el área de intersección celda–polígono (km², aproximación equirectangular local).',
    min_max='Mínimo y máximo sobre las celdas que intersecan el sector, sin ponderar.',
    wind='wind_speed_mps.mean = media ponderada de las velocidades de cada celda; mean_wind_vector = magnitud del vector medio '
         '(media ponderada de U y V). La magnitud del vector medio es siempre menor o igual que la media de las velocidades.',
    coverage='coverage_pct = parte del área del polígono que cae dentro de la grilla de 3 km; valid_pct = parte con valores finitos.')


def _anillo(r, f, det):
    """Valida un anillo GeoJSON [[lon, lat], …] -> lista de (lon, lat) sin cierre ni duplicados consecutivos, o None."""
    if not isinstance(r, list) or len(r) < 4:
        det.append(dict(field=f, reason='invalid_ring', message='Cada anillo debe ser una lista de al menos 4 posiciones [lon, lat] (cerrada).')); return None, False
    pts = []
    for n, q in enumerate(r):
        if not (isinstance(q, list) and len(q) in (2, 3) and all(_numero(x) and math.isfinite(x) for x in q)
                and -180 <= q[0] <= 180 and -90 <= q[1] <= 90):
            det.append(dict(field=f'{f}[{n}]', reason='invalid_position',
                            message='Posición GeoJSON [longitud, latitud] (WGS84, −180…180, −90…90).')); return None, False
        pts.append((float(q[0]), float(q[1])))
    cerrado = pts[0] == pts[-1]
    if cerrado: pts = pts[:-1]
    limpio = [p for k, p in enumerate(pts) if k == 0 or p != pts[k - 1]]
    if len(limpio) > 1 and limpio[0] == limpio[-1]: limpio = limpio[:-1]
    if len(set(limpio)) >= 4 and S.autointerseccion(limpio):          # antes del área: un «moño» tiene área neta nula
        det.append(dict(field=f, reason='self_intersection', message='El anillo se cruza a sí mismo.')); return None, cerrado
    if len(set(limpio)) < 3 or S.area_plana(limpio) <= 0:
        det.append(dict(field=f, reason='degenerate_polygon', message='Polígono degenerado: menos de 3 vértices distintos o área nula.')); return None, cerrado
    return limpio, cerrado


def validar_sectores(body, cfg):
    det = []
    modo, horas, inicio, avisos = _validar_ventana(body, cfg, CAMPOS_SECTORES, det)
    incluir = body.get('include_cells', True)
    if not isinstance(incluir, bool): det.append(dict(field='include_cells', message='Debe ser true o false.'))
    secs, salida = body.get('sectors'), []
    if secs is None: det.append(dict(field='sectors', message='Campo obligatorio.'))
    elif not isinstance(secs, list) or not secs: det.append(dict(field='sectors', message='Debe ser una lista no vacía.'))
    elif len(secs) > cfg.max_sectores: det.append(dict(field='sectors', message=f'Máximo {cfg.max_sectores} sectores por solicitud.'))
    else:
        vistos, total = {}, 0
        for k, s in enumerate(secs):
            f = f'sectors[{k}]'
            if not isinstance(s, dict): det.append(dict(field=f, message='Debe ser un objeto.')); continue
            for c in sorted(CAMPOS_SECTOR - set(s)): det.append(dict(field=f'{f}.{c}', message='Campo obligatorio.'))
            if 'id' in s: _validar_id(s, f, vistos, det, 'sectors')
            g = s.get('geometry')
            if g is None: continue
            if not isinstance(g, dict) or g.get('type') != 'Polygon':
                det.append(dict(field=f'{f}.geometry', reason='unsupported_geometry',
                                message="Debe ser un GeoJSON {'type': 'Polygon', 'coordinates': [[[lon, lat], …]]}.")); continue
            cs = g.get('coordinates')
            if not isinstance(cs, list) or not cs:
                det.append(dict(field=f'{f}.geometry.coordinates', reason='invalid_ring', message='Lista de anillos no vacía.')); continue
            nv = sum(len(r) for r in cs if isinstance(r, list)); total += nv
            if nv > cfg.max_vertices_sector:
                det.append(dict(field=f'{f}.geometry', reason='too_many_vertices', message=f'Máximo {cfg.max_vertices_sector} vértices por sector.')); continue
            anillos, abiertos = [], 0
            for n, r in enumerate(cs):
                a, cerrado = _anillo(r, f'{f}.geometry.coordinates[{n}]', det)
                anillos.append(a); abiertos += a is not None and not cerrado
            if any(a is None for a in anillos): continue
            for n, h in enumerate(anillos[1:], 1):
                if not S.dentro_de(h, anillos[0]).all():
                    det.append(dict(field=f'{f}.geometry.coordinates[{n}]', reason='hole_outside', message='El hueco debe quedar dentro del anillo exterior.'))
            av = [aviso('ring_not_closed', 'Algún anillo no repetía el primer vértice al final; se cerró automáticamente.')] if abiertos else []
            salida.append(dict(id=s.get('id'), anillos=anillos, avisos=av))
        if total > cfg.max_vertices_total:
            det.append(dict(field='sectors', reason='too_many_vertices', message=f'Máximo {cfg.max_vertices_total} vértices en total.'))
    if det: raise ErrorSolicitud(400, 'invalid_request', 'Solicitud inválida.', det)
    return modo, horas, inicio, salida, avisos, incluir


def _r(x):
    x = float(x); return round(x, 2) if math.isfinite(x) else None


def _estadisticas(vals, w):
    """vals (H, k, 4) RH %, T K, U, V; w (k,) pesos (km²). Devuelve (series por hora, resumen del periodo, fracción válida)."""
    v = vals.astype('float64')
    rh, t, u, vv = v[..., 0], v[..., 1] - 273.15, v[..., 2], v[..., 3]
    ws = np.hypot(u, vv)
    ok = np.isfinite(v).all(-1)                                       # (H, k)
    W = np.where(ok, w[None, :], 0.0); sw = W.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        def media(x): return np.where(sw > 0, (np.where(ok, x, 0.0) * W).sum(1) / sw, np.nan)
        def minimo(x): m = np.where(ok, x, np.inf).min(1); return np.where(np.isfinite(m), m, np.nan)
        def maximo(x): m = np.where(ok, x, -np.inf).max(1); return np.where(np.isfinite(m), m, np.nan)
        hor = dict(temperature_c=(minimo(t), media(t), maximo(t)), humidity_pct=(minimo(rh), media(rh), maximo(rh)),
                   wind_speed_mps=(minimo(ws), media(ws), maximo(ws)))
        um, vm = media(u), media(vv)
    series = []
    for h in range(v.shape[0]):
        e = {k: dict(min=_r(a[h]), mean=_r(b[h]), max=_r(c[h])) for k, (a, b, c) in hor.items()}
        e['mean_wind_vector'] = dict(u_mps=_r(um[h]), v_mps=_r(vm[h]), speed_mps=_r(math.hypot(um[h], vm[h])))
        series.append(e)

    def resumen(a, b, c):
        return dict(min=_r(np.nanmin(a)) if np.isfinite(a).any() else None,
                    mean=_r(np.nanmean(b)) if np.isfinite(b).any() else None,
                    max=_r(np.nanmax(c)) if np.isfinite(c).any() else None)
    res = {k: resumen(*x) for k, x in hor.items()}
    if np.isfinite(um).any():
        U, V = np.nanmean(um), np.nanmean(vm)
        res['mean_wind_vector'] = dict(u_mps=_r(U), v_mps=_r(V), speed_mps=_r(math.hypot(U, V)))
    else: res['mean_wind_vector'] = None
    valido = float((w * ok.all(0)).sum() / w.sum()) if w.sum() > 0 else 0.0
    return series, res, valido


def _vacio(tiempos):
    nulo = dict(min=None, mean=None, max=None)
    return [dict(time=tm, temperature_c=nulo, humidity_pct=nulo, wind_speed_mps=nulo, mean_wind_vector=None) for tm in tiempos]


def sectores_meteo(body, srv=None):
    srv = srv or servicio(); cfg = srv.cfg
    modo, horas, inicio, secs, avisos, incluir = validar_sectores(body, cfg)
    inicio = _inicio(srv, modo, inicio, horas)
    with _errores_servicio(srv):
        la, lo = S.ejes_ia()
        ye, xe = S.bordes(la), S.bordes(lo)
        # Geometría antes de la inferencia: un error de datos estáticos no gasta CPU del modelo
        geo = [S.superposicion(s['anillos'], la, lo) for s in secs]
        b, idx = _campo(srv, modo, inicio, horas)
    tiempos = [iso_hora(s) for s in b.t[idx]]
    F = b.ia[idx]                                                     # (H, 70, 35, 4): un solo campo para todos los sectores
    oeste, sur, este, norte = xe[0], ye[0], xe[-1], ye[-1]
    area_celda = float(np.median(S.km2(np.diff(ye)[:, None] * np.diff(xe)[None, :], la[:, None])))
    salida, celdas_total = [], 0
    for s, (fil, col, a_deg) in zip(secs, geo):
        ext = np.asarray(s['anillos'][0])
        total_deg = S.area_plana(s['anillos'][0]) - sum(S.area_plana(h) for h in s['anillos'][1:])
        area_km2 = float(S.km2(total_deg, ext[:, 1].mean()))
        av = list(s['avisos'])
        if area_km2 < area_celda:
            av.append(aviso('sector_smaller_than_cell', f'El sector ({area_km2:.2f} km²) es menor que una celda de ~{area_celda:.1f} km²: '
                                                        'los valores describen las celdas completas que toca, no el polígono.'))
        if not len(fil):
            av.append(aviso('outside_model_domain', 'El sector no se superpone con la grilla de 3 km del modelo: sin valores.'))
            lon_ok = (ext[:, 1] >= oeste) & (ext[:, 1] <= este); lat_ok = (ext[:, 0] >= sur) & (ext[:, 0] <= norte)
            if (lon_ok & lat_ok).any():
                av.append(aviso('possible_swapped_coordinates', 'Las coordenadas parecen estar en orden [lat, lon]; GeoJSON usa [lon, lat].'))
            salida.append(dict(id=s['id'], status='outside_domain',
                               coverage=dict(coverage_pct=0.0, valid_pct=0.0, cell_count=0, area_km2=round(area_km2, 3), covered_area_km2=0.0),
                               warnings=av, summary=None, series=_vacio(tiempos), **({'cells': []} if incluir else {})))
            continue
        w = S.km2(a_deg, la[fil])
        series, resumen, valido = _estadisticas(F[:, fil, col, :], w)     # extracción vectorizada de todas las celdas y horas
        cobertura = min(100.0, 100 * float(a_deg.sum()) / total_deg)
        estado = 'ok' if cobertura >= 99.99 else 'partial'
        if estado == 'partial':
            av.append(aviso('partial_coverage', f'Solo el {cobertura:.1f} % del sector cae dentro de la grilla de 3 km; '
                                                'las estadísticas describen únicamente esa parte.'))
        if valido < 1: av.append(aviso('missing_values', 'Algunas celdas no tienen valores finitos y se excluyeron.'))
        celdas_total += len(fil)
        item = dict(id=s['id'], status=estado,
                    coverage=dict(coverage_pct=round(cobertura, 2), valid_pct=round(cobertura * valido, 2), cell_count=int(len(fil)),
                                  area_km2=round(area_km2, 3), covered_area_km2=round(float(w.sum()), 3)),
                    warnings=av, summary=resumen, series=[dict(time=tm, **e) for tm, e in zip(tiempos, series)])
        if incluir:
            frac = a_deg / (np.diff(ye)[fil] * np.diff(xe)[col])
            item['cells'] = [dict(row=int(i), col=int(j), latitude=round(float(la[i]), 4), longitude=round(float(lo[j]), 4),
                                  overlap_km2=round(float(k), 4), cell_fraction=round(float(f), 4))
                             for i, j, k, f in zip(fil, col, w, frac)]
        salida.append(item)
    if b.stale: avisos.append(aviso('stale_data', b.aviso or 'Pronóstico calculado con un GFS guardado anterior.'))
    meta = dict(mode=modo, source=b.fuente, model_version=b.model_version, resolution_km=RESOLUCION_IA_KM,
                generated_at=iso(b.generado), stale=bool(b.stale), data_kind=_tipo_dato(modo, b.stale),
                start_time=tiempos[0], end_time=tiempos[-1], forecast_hours=horas, sectors=len(secs), cells_used=celdas_total,
                grid=dict(rows=70, cols=35, row0='sur', col0='oeste', cell_area_km2=round(area_celda, 2),
                          bounds=dict(west=round(float(oeste), 5), south=round(float(sur), 5), east=round(float(este), 5), north=round(float(norte), 5))),
                method=METODO_SECTORES, units={k: UNIDADES[k] for k in ('temperature_c', 'humidity_pct', 'wind_speed_mps', 'coordinates')},
                gfs=dict(downloaded_at=iso(b.descargado), run_initialisation=_corrida_iso(b.corrida)),
                disclaimer=AVISO_SEGURIDAD, notice=b.aviso, warnings=avisos)
    return dict(meta=meta, sectors=salida)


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


def acepta_gzip(valor):
    """True si el encabezado Accept-Encoding admite gzip con q > 0 (también vía `*`). Sin encabezado: False."""
    if not valor: return False
    pref = {}
    for parte in str(valor).split(','):
        trozos = [x.strip() for x in parte.split(';')]
        cod, q = trozos[0].lower(), 1.0
        for t in trozos[1:]:
            if t.lower().startswith('q='):
                try: q = float(t[2:])
                except ValueError: q = 0.0
        if cod: pref[cod] = q
    for cod in ('gzip', 'x-gzip'):
        if cod in pref: return pref[cod] > 0
    return pref.get('*', 0) > 0


def _cfg_http():
    try: return servicio().cfg
    except Exception:
        from .config import config
        return config()


def responder(handler, estado, obj, encabezados=None, cfg=None):
    """JSON con Content-Length exacto. Si el cliente acepta gzip y el cuerpo supera `gzip_min_bytes`, se envía comprimido
    (Content-Encoding: gzip); el JSON es el mismo byte a byte tras descomprimir. Vary: Accept-Encoding siempre que la
    compresión esté activa, para que ningún caché intermedio mezcle ambas variantes."""
    datos = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    cfg = cfg or _cfg_http()
    comprimir = (cfg.gzip_activo and len(datos) >= cfg.gzip_min_bytes
                 and acepta_gzip(getattr(handler, 'headers', None) and handler.headers.get('Accept-Encoding')))
    if comprimir: datos = gzip.compress(datos, compresslevel=cfg.gzip_nivel, mtime=0)
    handler.send_response(estado)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(datos)))
    handler.send_header('Cache-Control', 'no-store')
    if comprimir: handler.send_header('Content-Encoding', 'gzip')
    if cfg.gzip_activo: handler.send_header('Vary', 'Accept-Encoding')
    for k, v in (encabezados or {}).items(): handler.send_header(k, v)
    handler.end_headers()
    try: handler.wfile.write(datos)
    except (BrokenPipeError, ConnectionResetError): pass


RUTAS = {'/api/meteo/status': ('GET', lambda h, u: estado_meteo()),
         '/api/meteo/puntos': ('POST', lambda h, u: pronostico_puntos(leer_json(h, servicio().cfg.max_cuerpo_bytes))),
         '/api/meteo/grid': ('GET', lambda h, u: grid_meteo(parse_qs(u.query, keep_blank_values=True))),
         '/api/meteo/sectores': ('POST', lambda h, u: sectores_meteo(leer_json(h, servicio().cfg.max_cuerpo_sectores_bytes)))}


def _registrar(mensaje):
    try: servicio().registrar_error('api', mensaje)
    except Exception: pass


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
        return responder(handler, 200, fn(handler, url))
    except ErrorSolicitud as e:
        enc = {'Retry-After': str(int(math.ceil(e.reintentar_en)))} if e.reintentar_en else None
        if e.estado >= 500:
            LOG.warning('%s %s -> %d %s: %s', metodo, ruta, e.estado, e.codigo, e.mensaje)
            _registrar(f'{ruta} -> {e.estado} {e.codigo}: {e.mensaje}')
        return responder(handler, e.estado, e.cuerpo(), enc)
    except (BrokenPipeError, ConnectionResetError):
        pass
    except Exception:
        LOG.exception('Error inesperado en %s %s', metodo, ruta)
        _registrar(f'{ruta} -> 500 internal_error')
        return responder(handler, 500, dict(error='Error interno del servicio meteorológico.', code='internal_error'))
