# API meteorológica de AndesGuard AI (`/api/meteo/*`)

Estado: **fase 3**. Están disponibles `GET /api/meteo/status` y `POST /api/meteo/puntos`.
`/api/meteo/grid` y `/api/meteo/sectores` corresponden a la fase 4 y hoy responden `404 not_found`.

- Servidor: el mismo de Senda (`python app/senderismo.py`, puerto `PORT` o 8000). Mismo origen que la web, sin CORS.
- Implementación: `app/weather/api.py`, sobre el servicio compartido `app/weather/` (ver `docs/INFERENCE.md`).
- Los endpoints existentes (`GET /api/pronostico/{ruta}?modo=vivo|historico`, estáticos y `/teselas/...`) no cambian.

> **Cómo leer los ejemplos.** Los bloques marcados **«Resultado real»** se obtuvieron el 2 de diciembre de 2026 con el
> ensamble R13 y el servidor real en el entorno remoto. Los marcados **«Ilustrativo»** muestran la forma del JSON con
> valores inventados o abreviados: no son pronósticos.

---

## Convenciones

| Aspecto | Convención |
|---|---|
| Coordenadas | WGS84, grados decimales. En el cuerpo: `latitude` y `longitude` (no GeoJSON). Sur y oeste son negativos. |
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
| `model` | `available`, `id`, `model_version` (hash de pesos, estadísticas y configuración), `loaded` (si ya está en memoria), `load_s`, `families`, `members`, `resolution_km`, `grid`, `declared_metrics` (declaradas, no recalculadas). Si falta algo: `missing_weights`, `missing_static` o `error`. |
| `source` | Fuente GFS: `NOAA GFS vía Open-Meteo`, modelo `gfs_global`, `native_resolution_deg` 0,25, `approx_resolution_km` 27, `grid`, configuración de altitud. |
| `live` | GFS vivo guardado: `available`, `downloaded_at`, `verified_at`, `gfs_run_initialisation` (corrida publicada por Open-Meteo), `first_time`/`last_time`, `valid_until` (último inicio que aún permite 72 h completas), `age_hours`, `refresh_hours`, `needs_refresh`, `forecast_hours_available_from_now`, `max_forecast_hours`. |
| `cache` | Carpeta, archivos y tamaño en disco, bloques de predicción en memoria, `live_gfs_saved` y `live_prediction` (`"memoria"`, `"disco"` o `null`: si la predicción del GFS vivo ya está calculada). |
| `provider` | Estado de Open-Meteo **visto por este proceso**: `state` (`ok`, `cooldown`, `error` o `unknown` si aún no se le consultó), `cooldown_remaining_s`, `last_error`, `requests`, `http_429`, `retries`, `full_downloads`. |
| `historical` | Modo histórico: `available`, fuente (`data/test.npz` oficial), `first_time`, `last_time`, `valid_ranges` (inicios permitidos), `default_start`. |
| `limits` | `max_points`, `max_forecast_hours`, `max_body_bytes`. |
| `warnings` | `model_unavailable`, `no_live_gfs`, `stale_gfs`, `incomplete_gfs`, `provider_cooldown`, `provider_error`, `historical_unavailable`. |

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
| `stale` | `true` si el GFS vivo no pudo actualizarse y se usó el guardado anterior (ver «Datos incompletos»). |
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

## Códigos HTTP

| HTTP | `code` | Cuándo |
|---|---|---|
| 200 | — | Respuesta correcta. En `/puntos`, los puntos fuera de cobertura **no** son error: vuelven con `null` y advertencias. |
| 400 | `invalid_json` | Cuerpo que no es JSON UTF-8 válido (incluye `NaN`/`Infinity`, que no son JSON). |
| 400 | `invalid_body` | El JSON no es un objeto, o `Content-Length` inválido. |
| 400 | `invalid_request` | Campos faltantes, tipos o rangos inválidos, ids duplicados, demasiados puntos, `forecast_hours` fuera de 1…72, `start_time` en modo vivo. `details` lista **todos** los problemas con su `field`. |
| 400 | `start_time_out_of_range` | En histórico, el GFS oficial no tiene `forecast_hours` horas seguidas con contexto completo desde `start_time`. `details[0].valid_ranges` indica los inicios permitidos. |
| 404 | `not_found` | Ruta `/api/meteo/...` desconocida (incluye `grid` y `sectores` hasta la fase 4). |
| 405 | `method_not_allowed` | Método distinto de `GET` (status) o `POST` (puntos). Incluye el encabezado `Allow`. |
| 411 | `length_required` | `POST` sin `Content-Length`. |
| 413 | `body_too_large` | Cuerpo mayor que `max_body_bytes` (64 KiB por defecto). |
| 503 | `provider_unavailable` | Open-Meteo no respondió (HTTP 429, 5xx o red) y no hay GFS guardado que cubra el periodo. Incluye `Retry-After` y `retry_after_s` cuando se conoce la espera. |
| 503 | `forecast_unavailable` | El GFS disponible no cubre las horas pedidas con contexto completo (caché insuficiente o datos incompletos). |
| 503 | `model_unavailable` | Faltan pesos, `data/static.npz` o el registro de modelos. |
| 503 | `historical_unavailable` | `mode: "historico"` sin `data/test.npz`. |
| 500 | `internal_error` | Error inesperado (queda en el registro del servidor). |

Un HTTP 429 de Open-Meteo **no** se reenvía como 429 al cliente: el cliente no superó ningún límite propio. El servicio
respeta `Retry-After`, entra en enfriamiento (sin consultar al proveedor mientras dure) y responde con datos guardados
marcados `stale` o con 503 `provider_unavailable`.

---

## Datos incompletos, antiguos o fuera de cobertura

- **GFS vivo vigente** (verificado hace menos de 2 h): se reutiliza sin consultar a Open-Meteo.
- **GFS vencido:** la siguiente consulta en vivo intenta actualizarlo (una sola descarga compartida aunque lleguen muchas
  solicitudes a la vez). Si la corrida GFS no cambió, se renueva sin descargar.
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

## Límites y rendimiento

| Límite | Valor por defecto | Variable de entorno | Justificación |
|---|---|---|---|
| Puntos por solicitud | 100 | `ANDESGUARD_MAX_POINTS` | 100 puntos × 72 h ≈ 1,8 MB de JSON (medido). El campo se calcula una vez por solicitud: más puntos solo añaden extracción y serialización. Para cubrir zonas extensas conviene `/api/meteo/grid` (fase 4). |
| Horas por solicitud | 72 | `ANDESGUARD_MAX_FORECAST_HOURS` | La descarga vivo trae 96 h futuras y el modelo necesita 15 h posteriores a cada hora: ~80 h servibles. 72 h es la ventana que ya muestra Senda. |
| Tamaño del cuerpo | 65 536 bytes | `ANDESGUARD_MAX_BODY_BYTES` | 100 puntos ocupan ~7 KB; el margen admite ids largos sin permitir cuerpos abusivos. |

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

Recomendaciones:

- Consultar `GET /api/meteo/status` al abrir la vista para mostrar avisos (`stale_gfs`, `provider_cooldown`) sin
  provocar descargas.
- Agrupar todos los puntos de una vista en **una** solicitud (hasta 100) en lugar de una por punto.
- Mostrar siempre `meta.data_kind` / `meta.notice`: un pronóstico guardado o histórico no debe presentarse como actual.
- Tratar `ia: null` como «sin cobertura del modelo de 3 km», no como cero.
- Las solicitudes de la primera consulta vivo pueden tardar decenas de segundos (descarga e inferencia); usar un
  `timeout` holgado (≥ 120 s).
