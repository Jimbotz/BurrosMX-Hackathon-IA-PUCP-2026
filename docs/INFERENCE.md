# Inferencia del modelo meteorológico (servicio `app/weather/`)

Estado: fase 3. Servicio reutilizable (fase 2) y endpoints `GET /api/meteo/status` y `POST /api/meteo/puntos` (fase 3), documentados en `docs/WEATHER_API.md`. `grid` y `sectores` corresponden a la fase 4.

## Modelo en producción: ensamble R13

- Registro: `models/registry.json` (modelo activo `r13`). Para cambiar de modelo basta con registrar otro y elegirlo con `activo` o `ANDESGUARD_MODEL`. Los consumidores no cambian.
- 5 familias con promedio simple. La U-Net ConvNeXt destilada entra como la media de 3 semillas (0, 1, 2). Las demás familias usan la semilla 0.
- Los pesos están en `models/senderismo/<miembro>/{model.pt, stats.npz, args.json}` y se cargan con `modelo_r12.Corrida12`.
- Versión del modelo: `r13-<sha256[:12]>` de los 21 archivos de pesos, estadísticas y configuración. Se calcula sin cargar torch.

| Miembro | Parámetros | Semilla | sha256 (`model.pt`) |
|---|---|---|---|
| full_r12_moe_unet_distill | 1,832,328 | 0 | 7d460122… |
| full_r13_moe_unet_distill_s1 | 1,832,328 | 1 | 03611b38… |
| full_r13_moe_unet_distill_s2 | 1,832,328 | 2 | b6b01d2e… |
| full_r11_operator_distill | 301,444 | 0 | 7a373bb4… |
| full_r11_dilated_distill | 342,436 | 0 | b432ed6d… |
| full_r11_pyramid_distill | 414,052 | 0 | 0b1e2098… |
| full_r8_warp_oro | 259,206 | 0 | d1594070… |

Los sha256 completos están en `app/tests/weather/referencia_fase1.json`.

## Contrato de entrada y salida

- **Entrada:** `X (n, 17, 13, 4)` con RH %, T K, U y V m/s, más `t` como 'YYYYMMDDHH' UTC estrictamente creciente.
  - Grilla GFS de 0,25°: lat −7,25…−11,25 (fila 0 = norte), lon −79…−76 (columna 0 = oeste).
- **Normalización** (`stats.npz`, idéntica en los 7 miembros):
  - `mu_x/sd_x`: 13 canales (4 crudos, velocidad y vector unitario del viento, presión de vapor y rocío, media de ±12 h).
  - `mu_y/sd_y/scale` (4).
  - `base (24, 70, 35, 4)`: sesgo horario aprendido. Se suma al GFS interpolado.
  - `static (9, 70, 35)`: relieve normalizado. `mu_o/sd_o` solo en warp.
- **Contexto temporal por hora t:** lags −3…+3 h y las 00 UTC del día (8 pasos, 104 canales) más 26 canales de hora.
  - Para tener todas sus entradas hacen falta datos seguidos desde `min(t−15 h, 00 UTC del día − 12 h)` hasta `t+15 h`.
  - El servicio marca cada hora con `valido` (`inference.contexto_completo`) y **no muestra** horas sin contexto completo. El modelo habría usado rellenos para ellas.
- **Salida:** `(n, 70, 35, 4)` con RH % (acotada a 0–100), T K, U y V m/s.
  - Grilla WRF/DEM de 3 km: fila 0 = sur (latitudes crecientes), columna 0 = oeste.
  - La dispersión entre familias (`desv`) es una **medida de desacuerdo**, no una probabilidad calibrada.
- **Validaciones** (`inference.py`):
  - Formas y valores finitos.
  - Rangos físicos: RH 0–100, T 180–340 K (detecta °C), |viento| < 80 m/s.
  - Orientación de `static.npz`: GFS con norte primero, WRF con sur primero, oeste primero en ambas, y grilla igual a la de `gfs_forecast`.

## Fuente GFS en vivo: configuración de Open-Meteo

Medido el 2 de diciembre de 2026 con la API histórica de Open-Meteo (`gfs_global`), del 14 al 18 de julio de 2024 (120 h × 221 puntos), comparado con el `test.npz` oficial:

| Configuración | RH RMSE | T RMSE | U RMSE | V RMSE | Efecto en la salida IA (T) |
|---|---|---|---|---|---|
| **Por defecto de Open-Meteo** (con su ajuste de altitud) | 0.000 | 0.000 | 0.000 | 0.000 | idéntica |
| `elevation=nan` + `cell_selection=nearest` | 4.31 % | 2.58 K | 0.60 m/s | 0.52 m/s | sesgo +1.07 K, RMSE 2.41 K |

- La configuración por defecto reproduce exactamente el GFS de la competencia. Por eso el servicio la usa siempre: `ANDESGUARD_OM_SIN_AJUSTE_ALTITUD=false`, que ya es el valor por defecto.
- Antes Senda usaba `elevation=nan` y QuemaSegura la configuración por defecto. Ahora ambos comparten la misma descarga.
- La configuración forma parte de la clave de caché.

**Límites de esta comparación:**
- Se hizo con la **API histórica** (`historical-forecast-api.open-meteo.com`), 5 días y 120 h. Para la API de pronóstico (`api.open-meteo.com`) se asume el mismo procesamiento, pero no hay datos oficiales del periodo actual para verificarlo.
- La configuración alternativa cambia **a la vez** `elevation=nan` y `cell_selection=nearest`. No se midió cada parámetro por separado, así que la diferencia no se puede atribuir solo al ajuste de altitud.
- El efecto en la salida IA se midió en las 81 horas con contexto completo, comparando contra el ensamble alimentado con el `test.npz` oficial (no contra observaciones ni WRF).

## Servicio compartido (`app/weather/`)

| Archivo | Función |
|---|---|
| `config.py` | Parámetros. Todos se ajustan con `ANDESGUARD_*`. |
| `openmeteo.py` | Cliente con control de cuota: una solicitud a la vez, intervalo mínimo (2 s), reintentos con backoff exponencial y jitter, `Retry-After` y enfriamiento tras 429. |
| `inference.py` | Interfaz `ModeloMeteo`, `EnsambleFamilias` (carga única y perezosa, una inferencia a la vez), validaciones, contexto temporal. |
| `cache.py` | Claves estables, almacén `.npz` atómico, LRU y single-flight. |
| `forecast.py` | `ServicioMeteo`: datos GFS, bloques de predicción, ventanas y estado. |
| `spatial.py` | Ejes y dominio de las grillas, celda más cercana. |

- **Una descarga GFS para todo:**
  - 36 h pasadas y 96 h de pronóstico, compartidas por rutas, localidades y, más adelante, puntos, grilla y sectores.
  - Se considera fresca durante 2 h (`ANDESGUARD_GFS_REFRESH_HOURS`).
  - Al vencer, se consulta la corrida GFS publicada por Open-Meteo (`/data/ncep_gfs025|ncep_gfs013/static/meta.json`). Si no cambió y la caché aún cubre el periodo, se renueva sin descargar.
- **Una inferencia por contenido:**
  - La clave es la versión del modelo, la clave de la fuente (proveedor, parámetros, dominio y cobertura) y la huella de X y t.
  - Vivo: el bloque es toda la descarga. Histórico: días completos (−2 d / +2 d) alrededor de lo pedido.
  - Se guarda en memoria (LRU) y en disco, en `~/.cache/andesguard-weather` (`ANDESGUARD_CACHE_DIR`).
- **Concurrencia:** las solicitudes simultáneas con la misma clave comparten una descarga y una inferencia (single-flight), y la inferencia está serializada.
- **Errores:**
  - Si el proveedor falla al refrescar, se usa la caché anterior **solo si aún cubre las horas pedidas**, con `stale=true` y un aviso con su antigüedad.
  - Si no hay caché utilizable, se responde «no disponible» (HTTP 503 en Senda).
  - El modo vivo nunca usa datos históricos.

## Resultados de la fase 2 (2 de diciembre de 2026, contenedor remoto, CPU con 4 hilos)

Python 3.13.18, torch 2.14.1+cpu, numpy 2.5.5 y pandas 3.1.2.

### Rendimiento

| Métrica | Fase 1 (código anterior) | Fase 2 (servicio) |
|---|---|---|
| Carga del modelo (7 checkpoints) | 0.17 s (torch ya importado) | 0.89 s (incluye importar torch) |
| Inferencia | 5.47 s / 123 h | 7.84 s / 192 h (0.98 s por 24 h) |
| Primera ruta de Senda, histórico | 7.4 s | 8.4 s |
| Ruta con caché en memoria | — | 3.8–9.5 ms (media 4.9 ms) |
| QuemaSegura, histórico | 5.3 s (inferencia propia) | 0.06 s (reutiliza el bloque de Senda) |
| Respuesta tras reinicio, caché en disco | — | 0.106 s (histórico) / 1.02 s (vivo) |
| RAM máxima | 483 MB | 476 MB (vivo) / 686 MB (corrida de métricas completa) |
| Pesos | 22.5 MB `model.pt` + 7.2 MB `stats.npz` | igual |

### Modo vivo de punta a punta (Open-Meteo real)

| Paso | Resultado |
|---|---|
| Fase 1 | 1 descarga funcionó (2.4 s); las 2 siguientes recibieron HTTP 429 y Senda falló sin caché. |
| Fase 2, primera ruta | 22.1 s: 7 solicitudes (2 de metadatos de corrida + 5 lotes de la grilla), 1 descarga, 1 inferencia de 132 h (7.7 s). |
| Fase 2, otras 6 rutas | 0.028 s en total. |
| Fase 2, QuemaSegura | 0.06 s, misma descarga e inferencia. |
| Fase 2, reinicio del proceso | 0 solicitudes, 0 inferencias; la primera respuesta tarda 1.02 s. |

Uso real de Open-Meteo en la fase 2: 3 descargas completas en vivo (una de ellas con la configuración anterior) y 2 descargas históricas para comparar configuraciones. No hubo ningún HTTP 429.

### Concurrencia

| Prueba | Resultado |
|---|---|
| 16 hilos simulados pidiendo ventanas en vivo distintas a la vez | 1 descarga, 1 inferencia |
| Modelo real: 7 rutas de Senda + QuemaSegura a la vez, fecha nueva | 1 inferencia, 11.5 s |
| 8 hilos cargando el modelo real a la vez | 1 carga |
| Cliente Open-Meteo con 4 descargas simultáneas | nunca más de 1 solicitud abierta |

### Manejo de HTTP 429 (probado con simulaciones, sin consumir cuota)

- **Con `Retry-After`:** se espera exactamente lo indicado (segundos o fecha HTTP).
- **Sin `Retry-After`:** backoff `base · 2^k · (0.5 + jitter)`, con base de 5 s y máximo de 60 s. En la prueba, con base 1 s, dio 0.5, 1 y 2 s.
- **Reintentos:** como máximo 3. Después hay un enfriamiento de 300 s en el que no se consulta al proveedor.
- **Retry-After mayor de 90 s:** no se espera; se entra directo en enfriamiento.
- **4xx distinto de 429 o JSON inválido:** no se reintenta.
- **Errores de red:** se reintentan con backoff.
- **En el servicio:**
  - Si la caché anterior aún cubre las horas pedidas, se devuelve con `stale=true` y un aviso de su antigüedad.
  - Si no, se responde «no disponible»: HTTP 503 en Senda.
  - El modo vivo no usa datos históricos.
- **Pendiente:** el 429 real del proveedor no se observó en la fase 2.

### Paridad con la fase 1

La referencia (golden) se genera con el código del commit `b920eae` (`app/tests/weather/generar_golden.py`) y se verifica por huellas en `referencia_fase1.json`.

| Consumidor | Resultado |
|---|---|
| Senda, 7 rutas, histórico | Diferencia máxima 0.0 en `ia` y `gfs`; puntos y metadatos iguales salvo `meta.segundos`. |
| QuemaSegura, 15 jul 2024 | `horas`, `localidades` y `mapa` idénticos. |

**Cambios intencionales:**
- Senda `meta.segundos`: tiempo del bloque compartido.
- QuemaSegura `meta.gfs_utc` y `meta.inferencia`: rango y tiempos del bloque compartido.
- QuemaSegura, contexto completo en el borde final: el bloque anterior calculaba las 2 últimas horas de anticipación (18 jul 09–10 UTC) con contexto truncado, con diferencias de hasta 0.39 en los arreglos crudos. Para esa fecha no cambiaba ningún estado ni ventana.
- Modo vivo: la configuración de Open-Meteo se unificó (ver la sección anterior). No tiene golden porque los datos en vivo no son reproducibles.

### Limitaciones pendientes

- **Caché en vivo:** solo sirve mientras cubra 72 h desde la hora actual, unas 9 h después de la descarga. Pasado eso, si el proveedor falla, se responde 503.
- **Caché en disco:** no se limpia sola; ocupa unos 10 MB por bloque de predicción.
- **Endpoints:** `/api/meteo/status`, `/puntos`, `/grid` y `/sectores` quedan para las fases 3 y 4 (`ServicioMeteo.ventana()` y `estado()` ya entregan lo necesario).
- **`README.md`:** dice que el ajuste de altitud está «desactivado». Ya no es cierto y debe corregirlo su responsable.
- **`requirements.txt`:** todavía no fija versiones.

## Reconstruir el entorno remoto

El contenedor es efímero. Para reconstruir los datos, el entorno virtual y la referencia, sin pasar nada por una laptop:

1. **Red** del entorno de nube (`burrosmx-weather-ai`): `api.open-meteo.com`, `historical-forecast-api.open-meteo.com`, `download.pytorch.org`, `download-r2.pytorch.org`, `www.kaggle.com` y `storage.googleapis.com`.
2. **Credencial de Kaggle:** se guarda como secreto de red del entorno para `www.kaggle.com`, nunca en el repositorio ni en variables visibles. La cuenta debe haber aceptado las reglas de la competencia.
3. **Datos oficiales, archivo por archivo** (nunca el dataset completo):

```bash
mkdir -p data
```

```bash
for f in static.npz test.npz; do curl -sSL -o "data/$f" "https://www.kaggle.com/api/v1/competitions/data/download/hackathon-ia-pucp-2026/$f"; done
```

   sha256 esperados: `static.npz` `0e181ff3…2165` y `test.npz` `97894492…c0bd` (completos en `referencia_fase1.json`).

4. **Dependencias**, en un entorno virtual fuera del repositorio:

```bash
python3 -m venv ~/.venv-weather
```

```bash
~/.venv-weather/bin/pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu
```

```bash
~/.venv-weather/bin/pip install numpy pandas requests
```

5. **Referencia de la fase 1:**

```bash
~/.venv-weather/bin/python app/tests/weather/generar_golden.py
```

   El comando debe imprimir «Golden idéntico a la fase 1.».

6. **Pruebas:** ver la sección siguiente.

## Ejecutar las pruebas

```bash
cd app/tests/weather && python -m unittest test_openmeteo test_cache test_servicio test_integracion
```

```bash
python app/tests/weather/generar_golden.py
```

El segundo comando reconstruye la referencia de la fase 1 desde el commit `b920eae` y verifica sus huellas.

Los tests de integración necesitan `data/static.npz` y `data/test.npz`, que se descargan archivo por archivo desde Kaggle. Las pruebas de 429 y de concurrencia usan simulaciones y no consumen cuota de Open-Meteo.

## Limitaciones

- Son estimaciones de 3 km, no mediciones en la posición GPS. El viento a 10 m no equivale al viento a la altura de vuelo de un dron.
- El modelo se entrenó con datos de febrero a junio de 2024. Fuera de esa temporada puede haber cambio de régimen.
- Sin precipitación, nubosidad ni ráfagas: no son salidas del modelo.
- La caché en vivo solo sirve mientras cubra 72 h desde la hora actual: unas 9 h después de la descarga.
