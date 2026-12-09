# API meteorológica de AndesGuard AI (`/api/meteo/*`)

Estado: **fase 4**. Están disponibles `GET /api/meteo/status`, `POST /api/meteo/puntos` (fase 3),
`GET /api/meteo/grid` y `POST /api/meteo/sectores` (fase 4).

- Servidor: el mismo de Senda (`python app/senderismo.py`, puerto `PORT` o 8000). Mismo origen que la web, sin CORS.
- Implementación: `app/weather/api.py`, sobre el servicio compartido `app/weather/` (ver `docs/INFERENCE.md`).
- Los endpoints existentes (`GET /api/pronostico/{ruta}?modo=vivo|historico`, estáticos y `/teselas/...`) no cambian. Fase 6B: `meta` de `/api/pronostico/{ruta}` añade `modeloId` y `modeloVersion` (identidad del modelo activo, la misma que `model_version` de `/api/meteo/*`).

| Endpoint | Para qué sirve |
|---|---|
| `GET /api/meteo/status` | Estado del modelo, del GFS guardado, de la caché y del proveedor (sin descargas ni inferencias). |
| `POST /api/meteo/puntos` | Series horarias en coordenadas concretas (celda más cercana). |
| `GET /api/meteo/grid` | Un campo completo (una variable, una hora) para dibujar mapas: 70 × 35 (IA) o 17 × 13 (GFS). |
| `POST /api/meteo/sectores` | Estadísticas horarias por polígono GeoJSON (zonas de búsqueda, sectores de trabajo). |

Los cuatro leen el **mismo** bloque de predicción en caché (también el de Senda y QuemaSegura): ninguno ejecuta una
inferencia por punto, variable o sector.

> **Cómo leer los ejemplos.** Los bloques marcados **«Resultado real»** se obtuvieron el 2 de diciembre de 2026 con el
> ensamble R13 y el servidor real en el entorno remoto. Los marcados **«Ilustrativo»** muestran la forma del JSON con
> valores inventados o abreviados: no son pronósticos.

---

## Convenciones

| Aspecto | Convención |
|---|---|
| Coordenadas | WGS84, grados decimales. Sur y oeste son negativos. En `/puntos`: `latitude` y `longitude`. En `/sectores`: GeoJSON, cada posición es **`[longitud, latitud]`**. En `/grid`: ejes `latitudes` y `longitudes`. |
| Tiempo | ISO 8601 en UTC con sufijo `Z`, en punto: `2026-12-02T21:00:00Z`. Perú es UTC−5. |
| Temperatura | `temperature_c` en °C (el modelo trabaja en K; se convierte con −273,15). |
| Humedad | `humidity_pct`, humedad relativa en % (0–100). |
| Viento | `u_mps` (positivo hacia el este), `v_mps` (positivo hacia el norte), `wind_speed_mps = sqrt(u² + v²)`, todo en m/s a 10 m. No se entrega dirección. |
| Redondeo | 2 decimales. La velocidad se calcula antes de redondear U y V, por lo que puede diferir ±0,01 de `hypot` sobre los valores redondeados. |
| Datos ausentes | `null` más una advertencia (`warnings`). Nunca `NaN` ni `Infinity` (el servidor serializa con `allow_nan=False`). |
| Errores | JSON `{"error": "<mensaje>", "code": "<código>", "details": [...]}`. `error` es texto, como en `/api/pronostico`. |
| Advertencias | Lista de objetos `{"code": "...", "message": "..."}`, en `meta.warnings` y en cada punto. |

### Grillas y orientación

| Grilla | Tamaño | Resolución | Orientación | Cobertura (centros) |
|---|---|---|---|---|
| Modelo IA (WRF/DEM) | 70 × 35 | ~3 km | fila 0 = **sur**, columna 0 = oeste | lat −10,264…−8,403; lon −78,033…−77,104 |
| GFS (entrada) | 17 × 13 | 0,25° (~27 km) | fila 0 = **norte**, columna 0 = oeste | lat −7,25…−11,25; lon −79…−76 |

Un punto está dentro de una grilla si cae a menos de media celda de sus centros extremos (mismo criterio que
`riesgo.celda`, usado por Senda). Los índices `row` y `col` que devuelve la API siguen la orientación de cada grilla.

### Método espacial (sin interpolación)

- **`ia`:** celda más cercana de la grilla de 3 km. El valor es el promedio modelado de una celda de ~3 × 3 km, **no**
  una medición en la coordenada GPS exacta. Es el mismo criterio que usa Senda para los senderos.
- **`gfs`:** punto más cercano de la grilla GFS **nativa** de 0,25°, sin interpolar: exactamente el dato que recibe el
  modelo como entrada. (Senda, en cambio, muestra un GFS interpolado a 3 km para comparar; este endpoint no lo hace.)
- Cada punto informa en `cells` la celda usada: índices, coordenadas del centro, distancia al punto y, para la celda IA,
  la altura del DEM (`elevation_m`). Con el relieve andino, la altura de la celda puede diferir mucho de la del punto.

---

## `GET /api/meteo/status`

Informa el estado del modelo, del GFS guardado, de la caché y del proveedor. **No descarga datos ni ejecuta el modelo**
(solo lee archivos locales; la primera llamada calcula el hash de los pesos, ~0,08 s).

```bash
curl -s http://localhost:8000/api/meteo/status
```

Siempre responde **200** (es un informe). El campo `status` resume:

| `status` | Significado |
|---|---|
| `ok` | Modelo disponible y GFS vivo guardado vigente (menos de `refresh_hours`) que cubre al menos 24 h desde la hora actual; proveedor sin enfriamiento. |
| `degraded` | El modelo funciona, pero falta GFS vivo, está vencido, cubre menos de 24 h o el proveedor está en enfriamiento. `/puntos` puede intentar descargar o responder `stale`/503. |
| `unavailable` | Faltan pesos, `data/static.npz` o el registro de modelos. |

Campos:

| Campo | Contenido |
|---|---|
| `model` | `available`, `id`, `name` (p. ej. «R13 compacto»), `status` (`provisional`, `candidato`, `definitivo`…), `model_version` (**fase 6B:** `<id>-<huella de inferencia[:12]>`, que cubre pesos, estadísticas, configuración, `static.npz`, código de inferencia, estrategia de combinación y preprocesado; ver `docs/MODEL_INTEGRATION.md`), `weights_fingerprint` (identidad de las fases 1–5, solo pesos/estadísticas/configuración: `r13-2a08b3eb4286`), `loaded`, `load_s`, `families`, `members`, `adapters`, `combination`, `verified_metrics` (solo métricas medidas para **este mismo** modelo; `null` en el R13 compacto), `validation_status` (`sin_validacion_supervisada` en el R13 compacto), `kaggle_submission` (`null`: el R13 compacto nunca se envió), `historical_reference` (métricas de **otros** ensambles, con `advertencia` explícita; no son del modelo activo), `fallback` (`{used:false}` o `{used:true, requested, reason}` si se activó el respaldo explícito `ANDESGUARD_MODEL_FALLBACK`), `resolution_km`, `grid`, `declared_metrics` (**obsoleto, siempre `null`** desde la fase 6B; se conserva por compatibilidad). Si falta algo: `missing_weights`, `missing_static` o `error`. |
| `source` | Fuente GFS: `NOAA GFS vía Open-Meteo`, modelo `gfs_global`, `native_resolution_deg` 0,25, `approx_resolution_km` 27, `grid`, configuración de altitud. |
| `live` | GFS vivo guardado: `available`, `downloaded_at`, `verified_at`, `gfs_run_initialisation` (corrida publicada por Open-Meteo), `first_time`/`last_time`, `valid_until` (último inicio que aún permite 72 h completas), `age_hours`, `refresh_hours`, `needs_refresh`, `forecast_hours_available_from_now`, `max_forecast_hours`. |
| `cache` | Carpeta (`~/…` o solo el nombre si está fuera del home), archivos y tamaño en disco, bloques de predicción en memoria, `live_gfs_saved` y `live_prediction` (`"memoria"`, `"disco"` o `null`: si la predicción del GFS vivo ya está calculada). **Fase 5:** `policy` (`max_size_mb`, `retention_days`, `tmp_max_age_s`, `obsolete_grace_s`, `maintenance_interval_s`), `usage_pct`, `disk_io` (`reads`, `writes`, `write_errors`, `corrupt_discarded`) y `maintenance` (`runs`, `freed_mb_total`, `removed_total` por motivo, `last`: último mantenimiento con `removed`, `freed_mb`, `files_after`, `over_limit`, `errors`, `duration_s`). |
| `provider` | Estado de Open-Meteo **visto por este proceso**: `state` (`ok`, `cooldown`, `error` o `unknown` si aún no se le consultó), `cooldown_remaining_s`, `last_error`, `requests`, `http_429`, `retries`, `full_downloads`. |
| `historical` | Modo histórico: `available`, fuente (`data/test.npz` oficial), `first_time`, `last_time`, `valid_ranges` (inicios permitidos), `default_start`. |
| `limits` | `max_points`, `max_forecast_hours`, `max_body_bytes`, `max_sectors`, `max_vertices_per_sector`, `max_vertices_total`, `max_sectors_body_bytes`. |
| `metrics` | **Fase 5.** Contadores del proceso desde su arranque (se reinician con el servidor): `uptime_s`, `inferences`, `failed_inferences`, `hours_inferred`, `inference_seconds_total`, `last_inference_seconds`, `gfs_downloads`, `last_download_seconds`, `renewals_without_download` (corrida sin cambios: se renovó por metadatos), `prediction_cache` (`memory_hits`, `overlap_hits`: ventana histórica servida por un bloque ya en memoria que la cubre, `disk_hits`, `misses` = inferencias intentadas, `waited_for_inflight`: solicitudes que esperaron una inferencia en curso, `previous_served`: solicitudes en vivo que recibieron el pronóstico del GFS anterior mientras el del nuevo se calculaba) y `live_gfs_cache` (`fresh_hits`, `stale_served` y `stale_while_downloading`: de las anteriores, las que recibieron el GFS anterior porque otra solicitud seguía descargando el nuevo; no cuentan como error del proveedor). |
| `recent_errors` | **Fase 5.** Hasta 10 errores recientes `{at, source, type, message}` con `source` = `proveedor`, `modelo`, `cache_escritura`, `cache_mantenimiento` o `api` (respuestas 5xx). Los mensajes se sanean: rutas del repositorio como `<repo>`, de la caché como `<cache>` y del home como `~`. Nunca incluyen credenciales (el servicio no usa ninguna). |
| `http` | **Fase 5.** `gzip`, `gzip_min_bytes`, `gzip_level` y `cors` (desactivado: mismo origen). |
| `warnings` | `model_unavailable`, `model_fallback` (fase 6B), `no_live_gfs`, `stale_gfs`, `incomplete_gfs`, `provider_cooldown`, `provider_error`, `historical_unavailable`, `cache_over_limit` (fase 5: la caché supera su límite solo con archivos protegidos o en uso). |

**Transición de la fase 6B:** `model.declared_metrics` atribuía al modelo activo el LB 0,50752 y el CV F0 0,4954 del ensamble R13 de **36 miembros** (otro modelo). El campo **se conserva como obsoleto con valor `null`** para no romper consumidores; no se encontró ninguno que lo use (búsqueda en todas las ramas del repositorio, 3 dic 2026). Esas cifras quedan solo en `historical_reference`, rotuladas, y las métricas del modelo activo van en `verified_metrics` (`null` en el R13 compacto). Se retirará en una versión futura del contrato. Todos los demás cambios son aditivos: ningún campo de las fases 3–5 se elimina (prueba `TestCompatibilidadAPI`). Desde la fase 6B `model_version` del R13 compacto es `r13-796695d7915f` (antes `r13-2a08b3eb4286`, que sigue visible como `weights_fingerprint`); los ejemplos reales de este documento son anteriores y conservan el valor antiguo. El cambio invalida una vez la caché de predicciones (se recalcula sola); las predicciones son idénticas bit a bit.

Los campos de la fase 5 son **adicionales**: todos los de la fase 3 conservan nombre, tipo y significado (prueba
`test_contrato_ampliado_sin_romper_el_anterior`). `/status` sigue sin descargar, sin inferir y sin borrar archivos: el
mantenimiento de la caché corre al atender pronósticos (ver «Caché en disco»).

**Resultado real** (extracto, 2 dic 2026 21:59 UTC, caché del entorno remoto):

```json
{
 "status": "ok",
 "live": {
  "available": true,
  "downloaded_at": "2026-12-02T20:14:04Z",
  "verified_at": "2026-12-02T20:14:04Z",
  "gfs_run_initialisation": {"ncep_gfs025": "2026-12-02T12:00:00Z", "ncep_gfs013": "2026-12-02T12:00:00Z"},
  "first_time": "2026-12-01T08:00:00Z",
  "last_time": "2026-12-06T19:00:00Z",
  "valid_until": "2026-12-03T05:00:00Z",
  "age_hours": 1.76,
  "refresh_hours": 2.0,
  "needs_refresh": false,
  "forecast_hours_available_from_now": 80,
  "max_forecast_hours": 72
 },
 "cache": {"directory": "/root/.cache/andesguard-weather", "files_on_disk": 5, "size_on_disk_mb": 33.73,
           "prediction_blocks_in_memory": 1, "live_gfs_saved": true, "live_prediction": "memoria", "refresh_hours": 2.0},
 "provider": {"state": "unknown", "cooldown_remaining_s": 0.0, "last_error": null, "requests": 0, "http_429": 0,
              "retries": 0, "full_downloads": 0},
 "warnings": []
}
```

`provider.state` es `unknown` porque ese proceso acababa de arrancar y reutilizó el GFS guardado sin consultar a
Open-Meteo.

---

## `POST /api/meteo/puntos`

Series horarias del modelo (`ia`, 3 km) y del GFS de entrada (`gfs`, 0,25°) para varios puntos. Todos los puntos de una
solicitud se leen del **mismo** campo meteorológico: una solicitud nunca ejecuta una inferencia por punto. El campo es el
mismo bloque de predicción que usan Senda y QuemaSegura, en caché.

### Solicitud

```json
{
  "mode": "vivo",
  "points": [
    {"id": "punto-a", "latitude": -9.0, "longitude": -77.6}
  ],
  "forecast_hours": 24
}
```

| Campo | Tipo | Obligatorio | Regla |
|---|---|---|---|
| `mode` | texto | no (por defecto `"vivo"`) | `"vivo"` (GFS actual) o `"historico"` (GFS oficial de la competencia, julio–agosto 2024). |
| `points` | lista | **sí** | 1…`max_points` (100 por defecto) objetos. |
| `points[].id` | texto o entero | **sí** | Texto no vacío de hasta 64 caracteres, o entero. Único en la solicitud. Se devuelve tal cual. |
| `points[].latitude` | número | **sí** | −90…90, finito. |
| `points[].longitude` | número | **sí** | −180…180, finito. |
| `forecast_hours` | entero | no (por defecto 24) | 1…`max_forecast_hours` (72 por defecto). `24.0` o `"24"` no se aceptan. |
| `start_time` | texto ISO | no | **Solo en `historico`**: hora en punto con zona (`2024-07-20T12:00:00Z`). Por defecto `2024-07-15T05:00:00Z` (00:00 hora de Perú, el mismo ejemplo que Senda). En `vivo` la serie empieza siempre en la hora UTC actual y enviar `start_time` es un error. |

Los campos desconocidos se ignoran y generan la advertencia `unknown_fields` (útil para detectar errores de tipeo como
`forecast_hour`).

### Respuesta 200

```json
{
  "meta": {
    "mode": "vivo",
    "source": "NOAA GFS vía Open-Meteo",
    "model_version": "r13-2a08b3eb4286",
    "resolution_km": 3,
    "generated_at": "2026-12-02T20:14:13Z",
    "stale": false,
    "...": "metadatos complementarios (abajo)"
  },
  "points": [
    {
      "id": "punto-a", "latitude": -9.0, "longitude": -77.6,
      "coverage": {"ia": true, "gfs": true},
      "cells": {"ia": {...}, "gfs": {...}},
      "warnings": [],
      "series": [{"time": "...", "ia": {...}, "gfs": {...}}]
    }
  ]
}
```

**`meta`**: los seis campos del contrato original más metadatos complementarios.

| Campo | Contenido |
|---|---|
| `mode` | `vivo` o `historico`. |
| `source` | Origen del GFS que alimentó el modelo: `NOAA GFS vía Open-Meteo` o `GFS oficial de la competencia`. |
| `model_version` | Versión del modelo que generó la predicción (cambia si cambian los pesos). |
| `resolution_km` | 3: resolución de la serie `ia`. |
| `generated_at` | Cuándo se calculó el bloque de predicción (no cuándo se respondió): una respuesta en caché conserva la hora original. |
| `stale` | `true` si el GFS vivo no pudo actualizarse y se usó el guardado anterior (ver «Datos incompletos»), o si llegó un GFS nuevo y su pronóstico aún se está calculando: entonces se sirve el del GFS anterior, con su hora de descarga en el aviso. |
| `data_kind` | `pronostico_vivo`, `pronostico_guardado` (vivo con `stale: true`) o `historico`. Distingue datos actuales, guardados e históricos. |
| `start_time`, `end_time`, `forecast_hours`, `points` | Ventana devuelta y número de puntos. |
| `gfs` | `native_resolution_deg` 0,25, `approx_resolution_km` 27, `interpolated: false`, `downloaded_at`, `run_initialisation` (vivo). |
| `spatial_method` | Texto del método de selección de celdas (arriba). |
| `units` | Unidades de cada variable. |
| `notice` | Aviso legible para la interfaz (p. ej. antigüedad del GFS guardado) o `null`. |
| `warnings` | `stale_data`, `no_points_in_model_domain`, `unknown_fields`. |

**`points[]`**: mismo orden que la solicitud.

| Campo | Contenido |
|---|---|
| `id`, `latitude`, `longitude` | Los enviados. |
| `coverage` | `{"ia": bool, "gfs": bool}`: si el punto cae dentro de cada grilla. |
| `cells.ia` | `row`, `col` (fila 0 = sur), `latitude`/`longitude` del centro, `elevation_m` (DEM), `distance_km`; `null` fuera del dominio. |
| `cells.gfs` | `row`, `col` (fila 0 = norte), `latitude`/`longitude` del punto de grilla, `distance_km`; `null` fuera. |
| `warnings` | `outside_model_domain`, `outside_gfs_domain`, `missing_values`. |
| `series` | `forecast_hours` elementos `{"time", "ia", "gfs"}`. `ia` y `gfs` tienen `temperature_c`, `humidity_pct`, `u_mps`, `v_mps`, `wind_speed_mps`, o son `null` si el punto está fuera de esa grilla. |

### Ejemplos

```bash
curl -s -X POST http://localhost:8000/api/meteo/puntos \
  -H 'Content-Type: application/json' \
  -d '{"mode":"vivo","points":[{"id":"huaraz","latitude":-9.53,"longitude":-77.53}],"forecast_hours":24}'
```

**Resultado real** (2 dic 2026; primer punto y primeras 2 horas de 24; `meta.spatial_method` y `meta.units` omitidos):

```json
{
 "meta": {
  "mode": "vivo", "source": "NOAA GFS vía Open-Meteo", "model_version": "r13-2a08b3eb4286", "resolution_km": 3,
  "generated_at": "2026-12-02T20:14:13Z", "stale": false, "data_kind": "pronostico_vivo",
  "start_time": "2026-12-02T21:00:00Z", "end_time": "2026-12-03T20:00:00Z", "forecast_hours": 24, "points": 1,
  "gfs": {"source": "NOAA GFS vía Open-Meteo", "native_resolution_deg": 0.25, "approx_resolution_km": 27,
          "interpolated": false, "downloaded_at": "2026-12-02T20:14:04Z",
          "run_initialisation": {"ncep_gfs025": "2026-12-02T12:00:00Z", "ncep_gfs013": "2026-12-02T12:00:00Z"}},
  "notice": null, "warnings": []
 },
 "points": [{
  "id": "huaraz", "latitude": -9.53, "longitude": -77.53,
  "coverage": {"ia": true, "gfs": true},
  "cells": {"ia": {"row": 27, "col": 18, "latitude": -9.5359, "longitude": -77.541, "elevation_m": 3187.2, "distance_km": 1.37},
            "gfs": {"row": 9, "col": 6, "latitude": -9.5, "longitude": -77.5, "distance_km": 4.69}},
  "warnings": [],
  "series": [
   {"time": "2026-12-02T21:00:00Z",
    "ia":  {"temperature_c": 17.01, "humidity_pct": 40.57, "u_mps": 2.3, "v_mps": -5.52, "wind_speed_mps": 5.98},
    "gfs": {"temperature_c": 14.7, "humidity_pct": 65.0, "u_mps": 2.79, "v_mps": 1.81, "wind_speed_mps": 3.33}},
   {"time": "2026-12-02T22:00:00Z",
    "ia":  {"temperature_c": 15.91, "humidity_pct": 43.25, "u_mps": 1.9, "v_mps": -6.14, "wind_speed_mps": 6.42},
    "gfs": {"temperature_c": 14.6, "humidity_pct": 61.0, "u_mps": 2.51, "v_mps": 1.28, "wind_speed_mps": 2.82}}
  ]
 }]
}
```

Modo histórico con inicio propio y puntos dentro y fuera de cobertura:

```bash
curl -s -X POST http://localhost:8000/api/meteo/puntos \
  -H 'Content-Type: application/json' \
  -d '{"mode":"historico","start_time":"2024-07-15T05:00:00Z","forecast_hours":3,
       "points":[{"id":"huaraz","latitude":-9.53,"longitude":-77.53},
                 {"id":"chimbote","latitude":-9.07,"longitude":-78.59},
                 {"id":"lima","latitude":-12.05,"longitude":-77.04}]}'
```

**Resultado real** (extracto: primera hora de cada punto):

```json
[
 {"id": "huaraz", "coverage": {"ia": true, "gfs": true}, "warnings": [],
  "series": [{"time": "2024-07-15T05:00:00Z",
   "ia":  {"temperature_c": 11.08, "humidity_pct": 48.4, "u_mps": 4.25, "v_mps": 0.3, "wind_speed_mps": 4.26},
   "gfs": {"temperature_c": 10.0, "humidity_pct": 85.0, "u_mps": -2.89, "v_mps": -1.41, "wind_speed_mps": 3.22}}]},
 {"id": "chimbote", "coverage": {"ia": false, "gfs": true},
  "warnings": [{"code": "outside_model_domain", "message": "Fuera del dominio de 3 km del modelo: ia = null."}],
  "series": [{"time": "2024-07-15T05:00:00Z", "ia": null,
   "gfs": {"temperature_c": 15.8, "humidity_pct": 85.0, "u_mps": -0.18, "v_mps": 2.6, "wind_speed_mps": 2.61}}]},
 {"id": "lima", "coverage": {"ia": false, "gfs": false},
  "warnings": [{"code": "outside_model_domain", "message": "Fuera del dominio de 3 km del modelo: ia = null."},
               {"code": "outside_gfs_domain", "message": "Fuera de la grilla GFS descargada: gfs = null."}],
  "series": [{"time": "2024-07-15T05:00:00Z", "ia": null, "gfs": null}]}
]
```

**Resultado real** de una solicitud inválida (400):

```json
{"error": "Solicitud inválida.", "code": "invalid_request", "details": [
 {"field": "mode", "message": "Debe ser uno de vivo, historico."},
 {"field": "forecast_hours", "message": "Debe ser un entero entre 1 y 72."},
 {"field": "start_time", "message": "Hora ISO 8601 con zona y en punto, p. ej. '2024-07-15T05:00:00Z'."},
 {"field": "points[0].longitude", "message": "Campo obligatorio."},
 {"field": "points[0].latitude", "message": "Número en grados decimales WGS84 entre −90 y 90."},
 {"field": "points[1].id", "message": "Identificador duplicado (también en points[0])."}]}
```

**Ilustrativo** (proveedor caído sin caché utilizable; 503 con encabezado `Retry-After: 90`):

```json
{"error": "El proveedor meteorológico no responde. Vuelve a intentarlo o abre el ejemplo histórico.",
 "code": "provider_unavailable", "retry_after_s": 90}
```

---

## `GET /api/meteo/grid`

Un campo completo de una variable en una hora, para dibujar mapas. Es el contrato que consume
`app/senderismo_web/sar/weather-grid.mjs` (`requestGrid` / `validateGrid`) en las ramas SAR.

```bash
curl -s 'http://localhost:8000/api/meteo/grid?variable=temperature_c&source=ia&mode=vivo&time=2026-12-02T22:00:00Z'
```

| Parámetro | Obligatorio | Valores | Por defecto |
|---|---|---|---|
| `variable` | **sí** | `temperature_c`, `humidity_pct`, `u_mps`, `v_mps`, `wind_speed_mps` | — |
| `source` | no | `ia` (modelo, 70 × 35, ~3 km) o `gfs` (entrada GFS nativa, 17 × 13, 0,25°) | `ia` |
| `mode` | no | `vivo` o `historico` | `vivo` |
| `time` | no | Hora ISO 8601 con zona y en punto (`2026-12-03T12:00:00Z`) | vivo: hora UTC actual; histórico: `2024-07-15T05:00:00Z` |
| `model` | no | `init53`: el modelo enviado a Kaggle, solo con `source=ia&mode=historico` y las 8 horas del 15 jul 2024 (00, 03 … 21 UTC) | modelo activo del registro |

Horas admitidas:
- `source=ia`: horas del bloque con contexto GFS completo. En vivo incluye horas pasadas del GFS vigente (con
  advertencia `past_time`: es el valor del modelo, no una observación) y futuras hasta ~80 h.
- `source=gfs`: cualquier hora presente en el GFS (no necesita contexto, porque no pasa por el modelo).
- Fuera de rango: 400 `time_out_of_range` con `details[0].valid_ranges`.
- `model=init53`: el servidor aplica los correctores de INIT53 (`models/init53/`) a la salida archivada de FUSION41 con el
  GFS de `data/test.npz`; reproduce la submission con error < 1e-7. `meta.model_version` = `init53-…` y `meta.model_name`.
  No hay INIT53 en vivo hasta integrar los checkpoints de FUSION41. `/api/meteo/status` lo describe en `kaggle_model`.

### Respuesta 200

```json
{"meta": {...}, "latitudes": [...], "longitudes": [...], "values": [[...], ...]}
```

- `values[fila][columna]`: `fila` indexa `latitudes` y `columna` indexa `longitudes`. Cada valor está asociado a las
  coordenadas de **su** fila y columna; no hay que invertir nada.
- **IA:** 70 filas × 35 columnas. `latitudes` crecientes (**fila 0 = sur**), `longitudes` crecientes (**columna 0 = oeste**),
  exactamente las coordenadas de la grilla WRF/DEM del modelo (redondeadas a 4 decimales).
- **GFS:** 17 × 13 en su orientación nativa: `latitudes` **decrecientes (fila 0 = norte)**, columna 0 = oeste. Ambos ejes
  son monótonos, como exige `validateGrid`. El GFS **no** se interpola: `interpolated: false` y `resolution_km: 27`.
- Valores no finitos: `null` más advertencia `missing_values` (no ocurre con el modelo actual).

`meta`:

| Campo | Contenido |
|---|---|
| `source`, `mode`, `variable`, `time` | Eco de la consulta (`time` normalizado a `YYYY-MM-DDTHH:00:00Z`). |
| `resolution_km` | 3 (IA) o 27 (GFS, aproximado). |
| `interpolated` | Siempre `false`: ningún campo se remuestrea. |
| `stale` | `true` si el GFS vivo no pudo actualizarse y se usó el guardado. |
| `model_version` | Versión del modelo (IA); `null` para `source=gfs`, que no es salida del modelo. |
| `data_kind` | `pronostico_vivo`, `pronostico_guardado` o `historico`. |
| `data_source` | Origen del GFS: `NOAA GFS vía Open-Meteo` o `GFS oficial de la competencia`. |
| `unit` | Unidad de la variable. |
| `generated_at` | Cuándo se calculó la predicción (IA); `null` en GFS. |
| `gfs_downloaded_at`, `gfs_run_initialisation` | Descarga y corrida GFS (vivo). |
| `age_hours` | Antigüedad del GFS vivo; `valid_until`: último inicio que aún permite 72 h completas (IA vivo). |
| `lead_hours` | Horas entre `time` y la hora actual (vivo); negativo = hora pasada. |
| `dimensions` | `{rows, cols}`. |
| `orientation` | `{row0: "sur"|"norte", col0: "oeste", values: "..."}`. |
| `native_resolution_deg` | 0,25 para GFS; `null` para IA. |
| `cell_size_deg` | Paso medio de la grilla `{lat, lon}` (IA: 0,02697° × 0,02734°). |
| `bounds` | Bordes exteriores de la grilla (centros extremos ± media celda): `{west, south, east, north}`. |
| `spatial_method` | Descripción (salida directa del modelo o GFS nativo, sin remuestreo). |
| `value_range` | `{min, max}` de los valores no nulos, útil para la escala de colores. |
| `notice`, `warnings` | Aviso legible y advertencias (`stale_data`, `past_time`, `missing_values`, `unknown_fields`). |

**Resultado real** (vivo, 2 dic 2026; ejes y valores abreviados, `meta.orientation.values` omitido):

```json
{
 "meta": {"source": "ia", "mode": "vivo", "variable": "temperature_c", "time": "2026-12-02T22:00:00Z", "resolution_km": 3,
          "interpolated": false, "stale": false, "model_version": "r13-2a08b3eb4286", "data_kind": "pronostico_vivo",
          "data_source": "NOAA GFS vía Open-Meteo", "unit": "°C", "generated_at": "2026-12-02T20:14:13Z",
          "gfs_downloaded_at": "2026-12-02T20:14:04Z",
          "gfs_run_initialisation": {"ncep_gfs025": "2026-12-02T12:00:00Z", "ncep_gfs013": "2026-12-02T12:00:00Z"},
          "age_hours": 2.14, "valid_until": "2026-12-03T05:00:00Z", "lead_hours": 0, "dimensions": {"rows": 70, "cols": 35},
          "orientation": {"row0": "sur", "col0": "oeste"}, "native_resolution_deg": null,
          "cell_size_deg": {"lat": 0.02697, "lon": 0.02734},
          "bounds": {"west": -78.04667, "south": -10.27769, "east": -77.08993, "north": -8.38961},
          "spatial_method": "Salida directa del modelo en su grilla 70×35 de ~3 km, sin remuestreo.",
          "value_range": {"min": -1.37, "max": 25.39}, "notice": null, "warnings": []},
 "latitudes": [-10.2642, -10.2372, -10.2103, "… 70 valores …", -8.4031],
 "longitudes": [-78.033, -78.0057, -77.9783, "… 35 valores …", -77.1036],
 "values": [[24.66, 24.88, 24.78, 24.58, 24.15, "… 35 por fila …"], "… 70 filas …"]
}
```

En esa respuesta, `values[27][18]` = 15.91 °C: el mismo valor que devolvió `/puntos` para Huaraz (celda 27, 18) a las
22:00 UTC. Las pruebas verifican que `/grid` y `/puntos` coinciden **exactamente** en las cinco variables.

---

## `POST /api/meteo/sectores`

Estadísticas horarias del campo de 3 km dentro de polígonos GeoJSON. Todos los sectores de una solicitud se calculan sobre
el mismo campo: una sola consulta al bloque en caché y extracción vectorizada de todas las celdas y horas.

### Solicitud

```json
{
  "mode": "vivo",
  "forecast_hours": 24,
  "sectors": [
    {"id": "sector-1",
     "geometry": {"type": "Polygon",
                  "coordinates": [[[-77.60, -9.60], [-77.45, -9.60], [-77.45, -9.45], [-77.60, -9.45], [-77.60, -9.60]]]}}
  ]
}
```

| Campo | Obligatorio | Regla |
|---|---|---|
| `mode`, `forecast_hours`, `start_time` | no | Igual que en `/puntos` (por defecto `vivo`, 24 h; `start_time` solo en histórico). |
| `sectors` | **sí** | 1…`max_sectors` (50) objetos `{id, geometry}`. |
| `sectors[].id` | **sí** | Texto no vacío (≤ 64) o entero, único. |
| `sectors[].geometry` | **sí** | GeoJSON `Polygon`: `coordinates` = lista de anillos; el primero es el exterior y los siguientes, huecos. Posiciones **`[longitud, latitud]`** (se admite una tercera coordenada de altura, que se ignora). Cada anillo debe tener ≥ 4 posiciones y repetir el primer vértice al final (si no, se cierra y se avisa con `ring_not_closed`). |
| `include_cells` | no | `true` (por defecto) incluye la lista de celdas de cada sector; `false` la omite para respuestas más ligeras. |

Validación (400 `invalid_request`; cada error indica `field` y `reason`):

| `reason` | Caso |
|---|---|
| `unsupported_geometry` | Tipo distinto de `Polygon` (`Point`, `MultiPolygon`, …). |
| `invalid_ring` | Anillo que no es una lista o tiene menos de 4 posiciones. |
| `invalid_position` | Posición no numérica, no finita o fuera de −180…180 / −90…90. |
| `degenerate_polygon` | Menos de 3 vértices distintos o área nula (vértices repetidos o colineales). |
| `self_intersection` | Dos aristas no contiguas se cruzan (por ejemplo, un «moño»). |
| `hole_outside` | Un hueco con vértices fuera del anillo exterior. |
| `too_many_vertices` | Más de 1000 vértices en un sector o 10 000 en la solicitud. |

### Método de pertenencia y estadísticas

- **Pertenencia por intersección geométrica.** Cada celda es el rectángulo cuyos bordes están a mitad de camino entre
  centros vecinos (media celda hacia afuera en los extremos). Una celda pertenece al sector si su rectángulo se superpone
  con el polígono, **aunque su centro quede fuera**. El recorte es Sutherland–Hodgman por franjas de latitud y luego por
  columnas, válido para polígonos cóncavos; los huecos restan su área. Es el mismo criterio que
  `sar/sector-weather.mjs` (`summarizeSector`): con el mismo grid, frontend y backend dan el mismo mínimo, media, máximo y
  número de celdas. Se verificó con dos sectores reales: un cuadrado de 36 celdas y un polígono cóncavo de 608 celdas
  (−0,07 / 10,47 / 24,5 °C en ambos).
- **Ponderación.** Las medias se ponderan por el área de intersección celda–polígono en km² (aproximación
  equirectangular local: 1° = 111,32 km, longitud × cos(latitud); en el dominio el factor varía menos de 0,5 %).
- **min / max:** sobre todas las celdas que intersecan el sector, sin ponderar. Con una celda tocada en un 1 %, su valor
  cuenta para el mínimo y el máximo, pero solo con ese 1 % de peso en la media.
- **Viento:** dos magnitudes distintas:
  - `wind_speed_mps.mean`: media ponderada de la velocidad de cada celda (√(U² + V²) celda a celda).
  - `mean_wind_vector`: media ponderada de U y de V, y la magnitud de ese vector medio.
  - La magnitud del vector medio es siempre ≤ la media de las velocidades. Por ejemplo, 3 m/s del este y 3 m/s del oeste
    dan `wind_speed_mps.mean = 3` y `mean_wind_vector.speed_mps = 0`.
- **Resumen del periodo (`summary`):** mínimo de los mínimos horarios, máximo de los máximos, media de las medias horarias y
  vector medio del periodo.
- **Cobertura y datos faltantes** (definiciones exactas):
  - `coverage_pct` = área del polígono dentro de la grilla de 3 km ÷ área total del polígono (calculado en grados², ver
    limitaciones). No depende de los valores. Fuera de la grilla **no** se extrapola.
  - Una celda es *válida en una hora* si sus cuatro variables (RH, T, U, V) son finitas en esa hora. Las estadísticas de
    cada hora usan solo las celdas válidas en esa hora; si ninguna lo es, esa hora devuelve `null` (no cero).
  - `valid_pct` = `coverage_pct` × (área de las celdas válidas en **todas** las horas ÷ área cubierta). Es la parte del
    polígono con datos completos en todo el periodo. `valid_pct < coverage_pct` va acompañado de la advertencia
    `missing_values`.
  - `cell_count` cuenta todas las celdas que intersecan el sector, tengan o no valores finitos.
  - `area_km2` usa el coseno de la latitud media del polígono y `covered_area_km2` suma el área de cada celda con su propia
    latitud, así que pueden diferir unas centésimas de porcentaje aunque `coverage_pct` sea 100 (por ejemplo, 5133,32 frente
    a 5131,96 km² en un sector real de 608 celdas).
  - Con el modelo R13 actual todos los valores son finitos, así que `valid_pct = coverage_pct`. Las ramas de datos
    faltantes se verifican con pruebas sintéticas.

### Respuesta 200

| Campo | Contenido |
|---|---|
| `meta` | `mode`, `source`, `model_version`, `resolution_km` (3), `generated_at`, `stale`, `data_kind`, `start_time`, `end_time`, `forecast_hours`, `sectors`, `cells_used`, `grid` (70 × 35, fila 0 = sur, área de celda ~9 km², bordes), `method` (textos de pertenencia, ponderación, min/max, viento y cobertura), `units`, `gfs`, `disclaimer`, `notice`, `warnings`. |
| `sectors[].id` | El enviado. |
| `sectors[].status` | `ok` (cobertura ≥ 99,99 %), `partial` (cobertura parcial: las estadísticas describen solo la parte cubierta) o `outside_domain` (sin celdas: `summary: null`). |
| `sectors[].coverage` | `coverage_pct`, `valid_pct`, `cell_count`, `area_km2` (área del polígono), `covered_area_km2`. |
| `sectors[].warnings` | `partial_coverage`, `outside_model_domain`, `possible_swapped_coordinates` (si invertir [lat, lon] lo haría caer en el dominio), `sector_smaller_than_cell`, `ring_not_closed`, `missing_values`. |
| `sectors[].summary` | `temperature_c`, `humidity_pct`, `wind_speed_mps` con `{min, mean, max}` y `mean_wind_vector` `{u_mps, v_mps, speed_mps}`; `null` fuera del dominio. |
| `sectors[].series` | Una entrada por hora: `time` más las mismas estadísticas. Fuera del dominio, las mismas horas con valores `null`. |
| `sectors[].cells` | (si `include_cells`) `[{row, col, latitude, longitude, overlap_km2, cell_fraction}]`: celdas usadas, sus centros, área de intersección y fracción de la celda cubierta. |

**Polígono menor que una celda:** con intersección geométrica siempre toca al menos una celda; se devuelve esa celda con
la advertencia `sector_smaller_than_cell` (el valor describe la celda de ~9 km², no el polígono). Un sector solo queda
sin celdas cuando está fuera de la grilla, y entonces no se inventan valores.

```bash
curl -s -X POST http://localhost:8000/api/meteo/sectores -H 'Content-Type: application/json' -d '{
  "mode": "vivo", "forecast_hours": 24, "include_cells": false,
  "sectors": [{"id": "sector-1", "geometry": {"type": "Polygon",
    "coordinates": [[[-77.6,-9.6],[-77.45,-9.6],[-77.45,-9.45],[-77.6,-9.45],[-77.6,-9.6]]]}}]}'
```

**Resultado real** (vivo, 2 dic 2026; sector `q0` de la medición de 10 sectores, primera hora y 2 celdas de 30):

```json
{
 "meta": {"mode": "vivo", "source": "NOAA GFS vía Open-Meteo", "model_version": "r13-2a08b3eb4286", "resolution_km": 3,
          "generated_at": "2026-12-02T20:14:13Z", "stale": false, "data_kind": "pronostico_vivo",
          "start_time": "2026-12-02T22:00:00Z", "end_time": "2026-12-03T21:00:00Z", "forecast_hours": 24,
          "sectors": 10, "cells_used": 286, "...": "grid, method, units, gfs, disclaimer, notice, warnings"},
 "sectors": [{
  "id": "q0", "status": "ok",
  "coverage": {"coverage_pct": 100.0, "valid_pct": 100.0, "cell_count": 30, "area_km2": 175.714, "covered_area_km2": 175.714},
  "warnings": [],
  "summary": {"temperature_c": {"min": 19.64, "mean": 22.63, "max": 27.15},
              "humidity_pct": {"min": 70.97, "mean": 87.08, "max": 98.94},
              "wind_speed_mps": {"min": 0.1, "mean": 2.87, "max": 6.77},
              "mean_wind_vector": {"u_mps": 2.17, "v_mps": 0.19, "speed_mps": 2.18}},
  "series": [{"time": "2026-12-02T22:00:00Z",
              "temperature_c": {"min": 21.6, "mean": 23.28, "max": 24.99},
              "humidity_pct": {"min": 81.52, "mean": 86.07, "max": 92.58},
              "wind_speed_mps": {"min": 3.48, "mean": 4.73, "max": 6.16},
              "mean_wind_vector": {"u_mps": 3.83, "v_mps": 2.65, "speed_mps": 4.65}}, "… 24 horas …"],
  "cells": [{"row": 6, "col": 3, "latitude": -10.1024, "longitude": -77.951, "overlap_km2": 1.7192, "cell_fraction": 0.1911},
            {"row": 6, "col": 4, "latitude": -10.1024, "longitude": -77.9237, "overlap_km2": 3.7088, "cell_fraction": 0.4123}, "…"]
 }]
}
```

**Resultado real** (histórico, 15 jul 2024 05:00 UTC, 3 h; resumen de cuatro casos):

| Sector | `status` | Cobertura | Celdas | Advertencias |
|---|---|---|---|---|
| Huaraz (0,15° × 0,15°) | `ok` | 100 % | 36 | — |
| Borde oeste (−78,2…−77,9) | `partial` | 48,89 % | 48 | `partial_coverage` |
| Lima | `outside_domain` | 0 % | 0 | `outside_model_domain` (`summary: null`) |
| Polígono de 0,006 km² | `ok` | 100 % | 1 | `sector_smaller_than_cell` |

> **Aviso (`meta.disclaimer`).** Estos valores resumen un campo modelado a 3 km. **No certifican que una zona sea segura**
> para búsqueda o rescate: no incluyen rachas, precipitación, visibilidad, avalanchas ni condiciones locales, y deben
> usarse junto con el criterio de los equipos en terreno.

---

## Códigos HTTP

| HTTP | `code` | Cuándo |
|---|---|---|
| 200 | — | Respuesta correcta. En `/puntos`, los puntos fuera de cobertura **no** son error: vuelven con `null` y advertencias. |
| 400 | `invalid_json` | Cuerpo que no es JSON UTF-8 válido (incluye `NaN`/`Infinity`, que no son JSON). |
| 400 | `invalid_body` | El JSON no es un objeto, o `Content-Length` inválido. |
| 400 | `invalid_request` | Campos faltantes, tipos o rangos inválidos, ids duplicados, demasiados puntos o sectores, `forecast_hours` fuera de 1…72, `start_time` en modo vivo; en `/grid`, `variable` ausente o inválida, `source`/`mode`/`time` inválidos o parámetros repetidos; en `/sectores`, geometrías inválidas (`reason`: `unsupported_geometry`, `invalid_ring`, `invalid_position`, `degenerate_polygon`, `self_intersection`, `hole_outside`, `too_many_vertices`). `details` lista **todos** los problemas con su `field`. |
| 400 | `start_time_out_of_range` | En histórico, el GFS oficial no tiene `forecast_hours` horas seguidas con contexto completo desde `start_time`. `details[0].valid_ranges` indica los inicios permitidos. |
| 400 | `time_out_of_range` | `/grid`: la hora `time` no está en el campo (IA: sin contexto GFS completo; GFS: fuera de los datos). `details[0].valid_ranges` indica las horas disponibles. |
| 404 | `not_found` | Ruta `/api/meteo/...` desconocida. |
| 405 | `method_not_allowed` | Método distinto de `GET` (`status`, `grid`) o `POST` (`puntos`, `sectores`). Incluye el encabezado `Allow`. |
| 411 | `length_required` | `POST` sin `Content-Length`. |
| 413 | `body_too_large` | Cuerpo mayor que `max_body_bytes` (64 KiB, `/puntos`) o `max_sectors_body_bytes` (1 MiB, `/sectores`). |
| 503 | `provider_unavailable` | Open-Meteo no respondió (HTTP 429, 5xx o red) y no hay GFS guardado que cubra el periodo. Incluye `Retry-After` y `retry_after_s` cuando se conoce la espera. |
| 503 | `forecast_unavailable` | El GFS disponible no cubre las horas pedidas con contexto completo (caché insuficiente o datos incompletos). |
| 503 | `model_unavailable` | Faltan pesos, `data/static.npz` o el registro de modelos, o la inferencia falló (fase 5: antes un fallo durante la inferencia llegaba como 500). |
| 503 | `historical_unavailable` | `mode: "historico"` sin `data/test.npz` (en `/grid`, también con `source=gfs`). |
| 500 | `internal_error` | Error inesperado (queda en el registro del servidor). |

Un HTTP 429 de Open-Meteo **no** se reenvía como 429 al cliente: el cliente no superó ningún límite propio. El servicio
respeta `Retry-After`, entra en enfriamiento (sin consultar al proveedor mientras dure) y responde con datos guardados
marcados `stale` o con 503 `provider_unavailable`.

---

## Datos incompletos, antiguos o fuera de cobertura

- **GFS vivo vigente** (verificado hace menos de 2 h): se reutiliza sin consultar a Open-Meteo.
- **GFS vencido:** la siguiente consulta en vivo intenta actualizarlo (una sola descarga compartida aunque lleguen muchas
  solicitudes a la vez). Si la corrida GFS no cambió, se renueva sin descargar.
  - Mientras una solicitud descarga el GFS nuevo, las demás esperan hasta 20 s. Si la descarga no ha terminado, reciben
    el GFS anterior con `stale: true` y el aviso «…; se está descargando un GFS más reciente.». Esto no se registra como
    error del proveedor. Medido en vivo el 3 dic 2026: una descarga de 153 s, en la que 7 solicitudes recibieron el GFS
    anterior.
- **Proveedor caído o con HTTP 429:**
  - Si el GFS guardado aún cubre las horas pedidas: respuesta 200 con `stale: true`, `data_kind: "pronostico_guardado"`,
    advertencia `stale_data` y `notice` con la fecha y antigüedad del dato (p. ej. «GFS guardado el 02/12 a las 15:14
    (hora de Perú), hace 3.0 h; el proveedor no respondió.»).
  - Si no lo cubre: 503 `provider_unavailable`. Nunca se rellena con datos históricos ni inventados.
- **Horas sin contexto completo:** el modelo necesita GFS desde 15 h antes hasta 15 h después de cada hora. Si falta, la
  hora no se sirve y la solicitud responde 503 `forecast_unavailable` (vivo) o 400 `start_time_out_of_range`
  (histórico). Por eso el máximo práctico en vivo es ~80 h y el límite configurado es 72 h.
- **Punto fuera del dominio de 3 km:** `ia: null`, `coverage.ia: false`, advertencia `outside_model_domain`. Si está
  dentro de la grilla GFS se devuelve igualmente el GFS nativo (es un dato real de la entrada, no una extrapolación).
- **Punto fuera de la grilla GFS:** `gfs: null` y advertencia `outside_gfs_domain`.
- **Valor no finito** (no ocurre con el modelo actual): `null` en esa variable y advertencia `missing_values`.

---

## Compresión HTTP, CORS y servidor (fase 5)

- **GZIP:** las respuestas JSON de `/api/meteo/*` y `/api/pronostico/*` se comprimen solo si:
  - el cliente envía `Accept-Encoding: gzip` (respetando `q=0` y `*`);
  - el cuerpo mide al menos `ANDESGUARD_GZIP_MIN_BYTES` (1024 bytes);
  - la compresión no está desactivada (`ANDESGUARD_GZIP=false`).
- **Encabezados y contenido:**
  - Se envía `Content-Encoding: gzip`, y `Content-Length` es el tamaño comprimido.
  - Siempre que la compresión está activa va `Vary: Accept-Encoding`.
  - El JSON descomprimido es idéntico byte a byte al no comprimido.
  - Los navegadores (`fetch`) descomprimen solos.
  - Los clientes que no envían el encabezado (curl sin `--compressed`, `urllib`) reciben JSON plano como antes.
  - Archivos estáticos y teselas no cambian.
- Nivel por defecto `ANDESGUARD_GZIP_LEVEL` = 6. Reduce 3–8 veces los bytes transmitidos: por ejemplo, 100 puntos ×
  72 h pasan de 1,84 MB a 230 KB en ~25 ms de CPU, y el `grid` IA de 17,4 KB a 6,2 KB. Bajo carga no cambió el
  rendimiento por proceso. Con nivel 1, `grandes` no ganó rendimiento y transmitió un 38 % más; con nivel 9 se ahorra
  un 7 % más a 5 veces el coste. Las mediciones están en `docs/WEATHER_BENCHMARKS.md`.

```bash
curl -s --compressed 'http://localhost:8000/api/meteo/grid?variable=temperature_c' -o grid.json -w '%{size_download} bytes\n'
```

- **CORS:** `/api/*` envía `Access-Control-Allow-Origin` solo a los orígenes de `ANDESGUARD_CORS_ORIGINS` (por defecto
  `https://localhost,capacitor://localhost`, la app Android de Capacitor) y responde al preflight `OPTIONS`. Lista
  explícita, nunca `*`. La web servida por el mismo servidor no lo necesita. La app Android toma la dirección del
  backend de `app/senderismo_web/api.mjs` (ver README).
- **Cola de conexiones:** `python app/senderismo.py` usa `ANDESGUARD_HTTP_BACKLOG` (128). Antes era la cola por defecto
  de Python, de 5 conexiones: con ráfagas de 25–100 clientes, el kernel descartaba conexiones y los clientes esperaban
  1–108 s a que se reintentaran. Ver `docs/WEATHER_BENCHMARKS.md`.
- El servidor sigue siendo `ThreadingHTTPServer` de la biblioteca estándar: un hilo por conexión, HTTP/1.0 y el GIL de
  Python. El rendimiento de un proceso está acotado a ~1 núcleo (medido).

---

## Límites y rendimiento

| Límite | Valor por defecto | Variable de entorno | Justificación |
|---|---|---|---|
| Puntos por solicitud | 100 | `ANDESGUARD_MAX_POINTS` | 100 puntos × 72 h ≈ 1,8 MB de JSON (medido). El campo se calcula una vez por solicitud: más puntos solo añaden extracción y serialización. Para cubrir zonas extensas conviene `/api/meteo/grid` o `/api/meteo/sectores`. |
| Horas por solicitud | 72 | `ANDESGUARD_MAX_FORECAST_HOURS` | La descarga vivo trae 96 h futuras y el modelo necesita 15 h posteriores a cada hora: ~80 h servibles. 72 h es la ventana que ya muestra Senda. |
| Tamaño del cuerpo | 65 536 bytes | `ANDESGUARD_MAX_BODY_BYTES` | 100 puntos ocupan ~7 KB; el margen admite ids largos sin permitir cuerpos abusivos. |
| Sectores por solicitud | 50 | `ANDESGUARD_MAX_SECTORS` | Cubre todas las zonas de una operación en una solicitud. El campo es uno solo; el coste crece con vértices × celdas tocadas. |
| Vértices por sector | 1000 | `ANDESGUARD_MAX_VERTICES_PER_SECTOR` | Admite contornos dibujados a mano o simplificados desde cartografía; un contorno más fino que la celda de 3 km no cambia el resultado. |
| Vértices por solicitud | 10 000 | `ANDESGUARD_MAX_VERTICES_TOTAL` | El recorte es Python puro: con 50 sectores × 72 h × 10 000 vértices el peor caso medido fue 0,52–0,55 s y 1,72 MB de JSON. |
| Tamaño del cuerpo (`/sectores`) | 1 048 576 bytes | `ANDESGUARD_MAX_SECTORS_BODY_BYTES` | 10 000 vértices con 6 decimales ocupan ~0,4 MB; 1 MiB deja margen para ids y espacios. |

`/grid` no tiene límites configurables: la respuesta tiene tamaño fijo (2450 celdas IA o 221 GFS, 2,5–19 KB).

**Mediciones reales** (2 dic 2026, CPU del entorno remoto, a través del servidor HTTP de `senderismo.py`):

| Caso | Tiempo |
|---|---|
| `GET /status`, primera llamada del proceso (hash de pesos y lectura de cachés) | 0,072–0,079 s |
| `GET /status`, siguientes | 0,004–0,007 s |
| `POST /puntos` histórico, caché vacía (carga del modelo + 1 inferencia de 192 h) | 10,6 s |
| `POST /puntos` histórico, misma predicción en memoria | 0,006–0,010 s |
| `POST /puntos` histórico tras reiniciar el proceso (predicción en disco) | 0,093 s |
| `POST /puntos` vivo, GFS guardado vigente y predicción en disco | 0,60 s |
| `POST /puntos` vivo, en memoria | 0,003 s |
| `POST /puntos` 100 puntos × 72 h, en memoria | 0,08–0,11 s (1,8 MB) |
| Llamadas a Open-Meteo durante esas mediciones | 0 |

**Mediciones reales de la fase 4** (2 dic 2026, mismo entorno, a través del servidor HTTP):

| Caso (histórico, salvo que se indique) | Tiempo | JSON |
|---|---|---|
| `GET /grid` IA, caché vacía (carga del modelo + 1 inferencia de 192 h) | 10,88 s | 16,6–19,0 KB |
| `GET /grid` IA, campo en memoria (5 variables) | 4,9–10,7 ms | 16,6–19,0 KB |
| `GET /grid` IA tras reiniciar el proceso (predicción en disco) | 0,166 s; luego 4,5–6,8 ms | — |
| `GET /grid` GFS | 1,5 ms | 2,5 KB |
| `POST /sectores` 10 sectores × 24 h (286 celdas) | 44,6 ms (repetido 25,7 ms; desde disco 34 ms) | 107,9 KB |
| `POST /sectores` 50 sectores × 72 h × 10 000 vértices (5840 celdas), con celdas | 0,51–0,52 s | 1,72 MB |
| Igual, `include_cells: false` | 0,553 s | 1,06 MB |
| 1 sector que abarca todo el dominio × 72 h (2450 celdas, cobertura 45,16 %) | 0,092 s | 298 KB |
| 16 solicitudes simultáneas (10 `grid` + 6 `sectores`) sobre un bloque nuevo | 11,19 s, todas 200 | 1 inferencia |
| Vivo, GFS guardado y predicción en disco: primer `grid` / siguientes | 0,129 s / 2,7–4,3 ms | — |
| Vivo, `sectores` 10 × 24 h / peor caso | 36 ms / 0,52–0,54 s | — |
| Llamadas a Open-Meteo durante todas estas mediciones | 0 | — |

Memoria (RSS máximo): 632,5 MB en el proceso que hizo dos inferencias de 192 h; 100–108 MB al servir desde la caché en
disco.

> **Sobre la medición en modo vivo.** Para no descargar de nuevo de Open-Meteo, esa ejecución subió **temporalmente** el
> intervalo de refresco a 6 h (`ANDESGUARD_GFS_REFRESH_HOURS=6`, solo en el proceso de medición). Así reutilizó el GFS ya
> guardado, descargado a las 20:14 UTC (2,14 h de antigüedad), y la predicción en disco. **No hubo ninguna descarga real
> nueva** (0 solicitudes), así que los tiempos vivo **no incluyen** descarga ni inferencia: miden el servicio con datos
> guardados. El valor por defecto de `refresco_h` sigue siendo **2 h** (`app/weather/config.py`). Con la configuración por
> defecto, ese GFS habría estado vencido y la primera consulta habría intentado actualizarlo (en la fase 2 se midieron
> 22,1 s con descarga e inferencia).

**Concurrencia (fase 5)** (un proceso, clientes locales por loopback; detalle y advertencias en
`docs/WEATHER_BENCHMARKS.md`). Con la caché caliente, 0 fallidas de 1 a 100 clientes:

| Endpoint | sol/s por proceso | p99 con 10 clientes | p99 con 100 clientes |
|---|---|---|---|
| `status` | 163–215 | 91 ms | 730 ms |
| `grid` | 210–248 | 78 ms | 637 ms |
| `puntos` | 101–117 | 166 ms | 1,12 s |
| `sectores` | 38–70 | 540 ms | 3,25 s |
| Solicitudes grandes (~1,5 MB) | ~2,4 | 8,9 s (p95) | 43 s |

- El proceso queda limitado a ~1 núcleo (GIL).
- Con la caché vacía y 100 solicitudes simultáneas hubo 1 descarga y 1 inferencia (proveedor simulado).
- 100 clientes locales **no** equivalen a 100 usuarios móviles reales.

La primera consulta vivo con el GFS vencido incluye además la descarga: en la fase 2 se midieron 22,1 s de principio a fin
(7 solicitudes a Open-Meteo, 1 descarga y 1 inferencia de 132 h), ver `docs/INFERENCE.md`. 16 solicitudes simultáneas
provocan 1 descarga y 1 inferencia (prueba `test_solicitudes_simultaneas_una_descarga_y_una_inferencia`).

---

## Limitaciones meteorológicas

- **Resolución:** `ia` es un campo de 3 km. Representa el promedio de una celda, no las condiciones en un punto de un
  sendero; en terreno andino la altura real del punto puede diferir cientos de metros de `cells.ia.elevation_m`.
- **Variables:** solo temperatura, humedad relativa y viento medio a 10 m (U, V). No hay rachas, precipitación, nubosidad
  ni dirección del viento.
- **Incertidumbre:** el servicio no publica intervalos de confianza. La dispersión entre familias del ensamble existe
  internamente, pero no es una probabilidad calibrada y no se expone en este endpoint.
- **Entrenamiento:** el modelo se entrenó con datos oficiales de la competencia (GFS → WRF, febrero a junio). En otras
  estaciones y con el GFS de Open-Meteo puede comportarse distinto; la equivalencia con el GFS oficial solo se verificó
  con la API histórica de Open-Meteo (ver `docs/INFERENCE.md`).
- **Dominio:** la serie `ia` cubre solo el rectángulo de 3 km (Cordillera Blanca y Callejón de Huaylas). Fuera de él no se
  extrapola.
- **Histórico:** `mode: "historico"` usa el GFS oficial de julio–agosto de 2024 (con un hueco el 31 de julio). Sirve para
  demostraciones y comparación, **no** describe el tiempo actual.
- **`/grid` GFS** es la entrada del modelo a 0,25° (~27 km), no una predicción de alta resolución. Se sirve en su grilla
  nativa, sin interpolar; un mapa que lo suavice visualmente no gana resolución.
- **`/grid` en vivo** admite horas pasadas del GFS vigente (advertencia `past_time`): son valores modelados, no
  observaciones.
- **Sectores:**
  - Solo `Polygon` (con huecos). `MultiPolygon` se envía como varios sectores.
  - El área usa una aproximación equirectangular local (error < 0,5 % en el dominio); la cobertura se calcula en grados.
  - min/max no se ponderan: una celda apenas tocada cuenta para los extremos.
  - Un polígono menor que una celda devuelve el valor de la celda completa (`sector_smaller_than_cell`).
  - **No certifican que una zona sea segura para rescate** (ver `meta.disclaimer`).
- **CORS:** los endpoints no envían encabezados CORS; están pensados para el mismo origen que `senderismo.py`.

---

## Integración para el equipo

JavaScript (navegador, mismo origen):

```js
async function pronosticoPuntos(puntos, horas = 24, mode = 'vivo') {
  const r = await fetch('/api/meteo/puntos', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode, forecast_hours: horas, points: puntos }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(`${data.code}: ${data.error}`);   // 400/503: mostrar data.error al usuario
  if (data.meta.stale) console.warn(data.meta.notice);          // dato guardado: indicarlo en la interfaz
  return data;
}

// Ejemplo: temperatura IA de la primera hora de cada punto (null si está fuera del dominio de 3 km)
const data = await pronosticoPuntos([{ id: 'campamento', latitude: -9.05, longitude: -77.6 }], 12);
for (const p of data.points) console.log(p.id, p.series[0].ia?.temperature_c ?? 'sin cobertura IA');
```

Python (`requests`):

```python
import requests

r = requests.post('http://localhost:8000/api/meteo/puntos', timeout=120, json={
    'mode': 'historico', 'forecast_hours': 6,
    'points': [{'id': 'huaraz', 'latitude': -9.53, 'longitude': -77.53}]})
if r.status_code == 503 and 'Retry-After' in r.headers:
    print('Reintentar en', r.headers['Retry-After'], 's')
r.raise_for_status()
for h in r.json()['points'][0]['series']:
    print(h['time'], h['ia']['temperature_c'], h['ia']['wind_speed_mps'])
```

### Mapas (`/grid`) y sectores (`/sectores`) para frontend y cartografía

- El contrato de `/grid` es el que valida `app/senderismo_web/sar/weather-grid.mjs` (`validateGrid`) en la rama SAR; se
  comprobó con las 6 respuestas reales (IA y GFS × temperatura, humedad y viento). Respetar el orden de cada eje tal como
  llega: IA tiene `latitudes` crecientes (fila 0 = sur) y GFS decrecientes (fila 0 = norte).
- **Ambas orientaciones verificadas con el código SAR.** `gridCells` y `summarizeSector` toman cada borde de celda con
  `min`/`max`, así que no dependen del sentido del eje. Con el GFS real (fila 0 = norte):
  - la celda que contiene Huaraz es la (9, 6), −9,625…−9,375 / −77,625…−77,375, con 17,8 °C, igual que `test.npz` en
    −9,5 / −77,5;
  - un sector cóncavo da el mismo resultado (18 celdas) con la grilla tal como llega o invertida.

  El código propio que recorra la grilla no debe suponer que `latitudes[0]` es el sur: debe usar el valor de cada
  latitud.
- Diferencias menores con `summarizeSector`:
  - el frontend pondera en grados² y el backend en km² (diferencia < 0,5 %);
  - el `cell_count` del frontend cuenta solo celdas con valor, el del backend todas las que intersecan;
  - el frontend no acepta huecos.
- Para pintar una celda, usar su centro (`latitudes[i]`, `longitudes[j]`) y medio paso a cada lado
  (`meta.cell_size_deg`); `meta.bounds` da el rectángulo exterior completo.
- Para la escala de colores, `meta.value_range`. Pintar `null` como «sin dato», nunca como cero.
- `/sectores` reproduce `summarizeSector` (`sar/sector-weather.mjs`): mismo mínimo, media, máximo y número de celdas. El
  backend añade la serie horaria, la cobertura en km² y el vector medio del viento.
- Las coordenadas GeoJSON van en orden **`[longitud, latitud]`**. Si un sector cae fuera y aparece
  `possible_swapped_coordinates`, revisar el orden.
- Para muchos sectores o 72 h, enviar `include_cells: false` (en el peor caso medido, 1,06 MB en lugar de 1,72 MB) y pedir las celdas solo al resaltar un sector.
- Mostrar `meta.disclaimer` junto a cualquier resumen de sector.

```js
// Mapa de temperatura IA (vivo) para la hora actual
const g = await (await fetch('/api/meteo/grid?variable=temperature_c&source=ia&mode=vivo')).json();
g.values.forEach((fila, i) => fila.forEach((v, j) => {
  if (v !== null) pintarCelda(g.latitudes[i], g.longitudes[j], g.meta.cell_size_deg, v, g.meta.value_range);
}));

// Resumen de un sector dibujado por cartografía (GeoJSON Polygon, [lon, lat])
const r = await fetch('/api/meteo/sectores', {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ mode: 'vivo', forecast_hours: 24, include_cells: false,
                         sectors: [{ id: 'zona-a', geometry: feature.geometry }] }),
});
const s = await r.json();
if (!r.ok) throw new Error(`${s.code}: ${s.details?.map(d => d.reason).join(', ') || s.error}`);
const z = s.sectors[0];   // z.status: ok | partial | outside_domain; z.summary es null fuera del dominio
```

Recomendaciones:

- Consultar `GET /api/meteo/status` al abrir la vista para mostrar avisos (`stale_gfs`, `provider_cooldown`) sin
  provocar descargas.
- Agrupar todos los puntos de una vista en **una** solicitud (hasta 100) en lugar de una por punto.
- Mostrar siempre `meta.data_kind` / `meta.notice`: un pronóstico guardado o histórico no debe presentarse como actual.
- Tratar `ia: null` como «sin cobertura del modelo de 3 km», no como cero.
- Las solicitudes de la primera consulta vivo pueden tardar decenas de segundos (descarga e inferencia); usar un
  `timeout` holgado (≥ 120 s).
