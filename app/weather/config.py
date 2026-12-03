"""Configuración del servicio meteorológico. Todo se puede ajustar con variables de entorno ANDESGUARD_*."""
import os
from dataclasses import dataclass, field
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent


def _env(nombre, defecto, tipo=str):
    v = os.environ.get(f'ANDESGUARD_{nombre}')
    return defecto if v in (None, '') else tipo(v)


@dataclass(frozen=True)
class Config:
    # Datos y modelo
    data_dir: Path = field(default_factory=lambda: Path(_env('DATA_DIR', str(ROOT / 'data'))))
    registry: Path = field(default_factory=lambda: Path(_env('MODEL_REGISTRY', str(ROOT / 'models' / 'registry.json'))))
    modelo: str = field(default_factory=lambda: _env('MODEL', ''))          # vacío: el "activo" del registro
    # Respaldo EXPLÍCITO si el modelo seleccionado se rechaza (vacío = sin respaldo: 503 model_unavailable). Su uso
    # se informa en /api/meteo/status (model.fallback) y su model_version es la que llevan todas las respuestas.
    modelo_respaldo: str = field(default_factory=lambda: _env('MODEL_FALLBACK', ''))
    torch_threads: int = field(default_factory=lambda: _env('TORCH_THREADS', os.cpu_count() or 4, int))
    # Caché en disco: fuera del repositorio por defecto (no se versiona ni ensucia git status)
    cache_dir: Path = field(default_factory=lambda: Path(_env('CACHE_DIR', str(Path.home() / '.cache' / 'andesguard-weather'))))
    # ~15 MB por bloque histórico de 192 h (media + dispersión). Con 4, seis ventanas históricas alternadas obligaban a
    # recargar desde disco (p99 485 ms con 10 clientes); con 8, todo en memoria (p99 184 ms). docs/WEATHER_BENCHMARKS.md
    bloques_en_memoria: int = field(default_factory=lambda: _env('BLOCKS_IN_MEMORY', 8, int))
    # Mantenimiento de la caché en disco (independiente del refresco meteorológico de `refresco_h`): tamaño máximo,
    # retención de archivos prescindibles, edad de temporales abandonados, gracia para obsoletos e intervalo mínimo
    # entre mantenimientos. Justificación con mediciones en docs/WEATHER_BENCHMARKS.md.
    cache_max_mb: float = field(default_factory=lambda: _env('CACHE_MAX_MB', 512.0, float))
    cache_retencion_dias: float = field(default_factory=lambda: _env('CACHE_RETENTION_DAYS', 7.0, float))
    cache_tmp_edad_s: float = field(default_factory=lambda: _env('CACHE_TMP_MAX_AGE_S', 3600.0, float))
    cache_gracia_s: float = field(default_factory=lambda: _env('CACHE_GRACE_S', 600.0, float))
    cache_intervalo_s: float = field(default_factory=lambda: _env('CACHE_MAINTENANCE_INTERVAL_S', 600.0, float))
    # Descarga GFS en vivo: una sola descarga compartida por todos los consumidores
    past_hours: int = 36            # contexto del modelo: 00 UTC del día + medias de ±12 h
    forecast_hours: int = 96        # 72 h mostradas + 15 h de contexto futuro + margen
    refresco_h: float = field(default_factory=lambda: _env('GFS_REFRESH_HOURS', 2.0, float))
    # Configuración de Open-Meteo por defecto (CON su ajuste de altitud y selección de celda por defecto): es la que
    # reproduce exactamente el GFS oficial de la competencia (medido: error 0.0 en 14–18 jul 2024). `elevation=nan` +
    # `cell_selection=nearest` se desvía (RMSE de T 2.58 K). Ver docs/INFERENCE.md.
    sin_ajuste_altitud: bool = field(default_factory=lambda: _env('OM_SIN_AJUSTE_ALTITUD', 'false', str).lower() in ('1', 'true', 'si', 'sí'))
    # Control de Open-Meteo
    intervalo_min_s: float = field(default_factory=lambda: _env('OM_MIN_INTERVAL_S', 2.0, float))   # entre solicitudes
    reintentos: int = field(default_factory=lambda: _env('OM_RETRIES', 3, int))
    backoff_base_s: float = field(default_factory=lambda: _env('OM_BACKOFF_BASE_S', 5.0, float))
    backoff_max_s: float = field(default_factory=lambda: _env('OM_BACKOFF_MAX_S', 60.0, float))
    espera_max_s: float = field(default_factory=lambda: _env('OM_MAX_WAIT_S', 90.0, float))         # si Retry-After pide más: enfriamiento sin esperar
    enfriamiento_s: float = field(default_factory=lambda: _env('OM_COOLDOWN_S', 300.0, float))      # tras agotar reintentos
    timeout_s: float = field(default_factory=lambda: _env('OM_TIMEOUT_S', 60.0, float))
    lote_puntos: int = 50
    # Ventana mostrada por defecto
    horizonte_h: int = 72
    # Límites de /api/meteo/puntos (ver docs/WEATHER_API.md): ~100 puntos × 72 h ≈ 2 MB de JSON; el campo se
    # calcula una vez por solicitud, así que el coste extra por punto es solo de extracción y serialización.
    max_puntos: int = field(default_factory=lambda: _env('MAX_POINTS', 100, int))
    max_horas_puntos: int = field(default_factory=lambda: _env('MAX_FORECAST_HOURS', 72, int))
    max_cuerpo_bytes: int = field(default_factory=lambda: _env('MAX_BODY_BYTES', 65536, int))
    # Límites de /api/meteo/sectores: el recorte por celdas es Python puro y crece con vértices × celdas tocadas;
    # con estos topes una solicitud completa se mantiene por debajo de ~1 s de CPU (medido en docs/WEATHER_API.md).
    max_sectores: int = field(default_factory=lambda: _env('MAX_SECTORS', 50, int))
    max_vertices_sector: int = field(default_factory=lambda: _env('MAX_VERTICES_PER_SECTOR', 1000, int))
    max_vertices_total: int = field(default_factory=lambda: _env('MAX_VERTICES_TOTAL', 10000, int))
    max_cuerpo_sectores_bytes: int = field(default_factory=lambda: _env('MAX_SECTORS_BODY_BYTES', 1048576, int))
    # Compresión GZIP de las respuestas JSON meteorológicas (solo si el cliente envía Accept-Encoding: gzip)
    gzip_activo: bool = field(default_factory=lambda: _env('GZIP', 'true', str).lower() in ('1', 'true', 'si', 'sí'))
    gzip_min_bytes: int = field(default_factory=lambda: _env('GZIP_MIN_BYTES', 1024, int))
    gzip_nivel: int = field(default_factory=lambda: _env('GZIP_LEVEL', 6, int))


# Contexto temporal que necesita el modelo para predecir la hora t con todas sus entradas:
# lags ±3 h, cada uno con su media de ±12 h (=> t−15 … t+15) y las 00 UTC del día con su media (=> 00 UTC − 12 h).
CONTEXTO_PASADO_H = 15
CONTEXTO_FUTURO_H = 15
CONTEXTO_INIT_H = 12

FUENTE_VIVO = 'NOAA GFS vía Open-Meteo'
FUENTE_OFICIAL = 'GFS oficial de la competencia'
FUENTE_ARCHIVO = 'GFS histórico de Open-Meteo'


def config():
    return Config()
