# Inferencia del modelo meteorológico (servicio `app/weather/`)

Estado: fase 6B. Servicio reutilizable (fase 2), endpoints `GET /api/meteo/status` y `POST /api/meteo/puntos` (fase 3) y `GET /api/meteo/grid` y `POST /api/meteo/sectores` (fase 4), documentados en `docs/WEATHER_API.md`. La fase 5 añade la política de la caché en disco, dependencias fijadas, compresión HTTP, métricas y pruebas de carga (`docs/WEATHER_BENCHMARKS.md`). La fase 6B generaliza la carga en manifiestos, adaptadores y estrategias de combinación intercambiables (`docs/MODEL_INTEGRATION.md`) y corrige la trazabilidad del modelo (`docs/MODEL_AUDIT.md`).

## Modelo en producción (provisional): R13 compacto

- **Qué es:** 7 checkpoints FULL en 5 familias, con promedio simple de familias. La U-Net ConvNeXt destilada entra como la media de 3 semillas (0, 1, 2) y las demás familias usan la semilla 0. Es el modelo **provisional** del producto hasta que el equipo defina el final.
- **Qué NO es:** no es el ensamble R13 de 36 miembros enviado a Kaggle (pesos adaptativos por hora × altura, con miembros CPU `n_*` y sin `full_r8_warp_oro`). **El R13 compacto no tiene score de Kaggle propio ni validación supervisada verificada.** El LB 0,50752 y el CV F0 0,4954 son de ese otro ensamble y solo aparecen en `referencia_historica` del registro, rotulados como tales (`docs/MODEL_AUDIT.md`).
- **Registro:** `models/registry.json` (id interno `r13`, nombre «R13 compacto», `estado: provisional`, esquema de manifiesto v2 con los sha256 de sus 21 artefactos). Se selecciona con `activo` o `ANDESGUARD_MODEL`; activación y recuperación en `docs/MODEL_INTEGRATION.md`.
- **Carga:** pesos en `models/senderismo/<miembro>/{model.pt, stats.npz, args.json}`, con el adaptador `corrida12` (`modelo_r12.Corrida12`). La combinación usa la estrategia `media_familias`, con `desv` = std entre familias.
- **Versión** (`model_version`): desde la fase 6B es `r13-<huella de inferencia[:12]>` = `r13-796695d7915f`. La huella cubre pesos, estadísticas, configuración, `static.npz`, código de `modelo*.py`, combinación y preprocesado. La identidad anterior (solo pesos, estadísticas y configuración) sigue publicada como `weights_fingerprint` = `r13-2a08b3eb4286`. Las predicciones son idénticas bit a bit antes y después del cambio.

| Miembro | Parámetros | Semilla | sha256 (`model.pt`) |
|---|---|---|---|
| full_r12_moe_unet_distill | 1,832,328 | 0 | 7d460122… |
| full_r13_moe_unet_distill_s1 | 1,832,328 | 1 | 03611b38… |
| full_r13_moe_unet_distill_s2 | 1,832,328 | 2 | b6b01d2e… |
| full_r11_operator_distill | 301,444 | 0 | 7a373bb4… |
| full_r11_dilated_distill | 342,436 | 0 | b432ed6d… |
| full_r11_pyramid_distill | 414,052 | 0 | 0b1e2098… |
| full_r8_warp_oro | 259,206 | 0 | d1594070… |

Los sha256 completos están en `models/registry.json` (`miembros.<m>.artefactos`) y en `app/tests/weather/referencia_fase1.json`.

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
  - Se guarda en memoria (LRU de `ANDESGUARD_BLOCKS_IN_MEMORY` = 8 bloques, ~15 MB cada bloque histórico de 192 h) y
    en disco, en `~/.cache/andesguard-weather` (`ANDESGUARD_CACHE_DIR`).
  - Con 4 bloques, seis ventanas históricas alternadas obligaban a recargar desde disco: p99 de 485 ms con 10 clientes,
    frente a 184 ms con 8. Ver `docs/WEATHER_BENCHMARKS.md`.
- **Concurrencia:** las solicitudes simultáneas con la misma clave comparten una descarga y una inferencia (single-flight), y la inferencia está serializada.
  - Medido en la fase 5, con el proveedor simulado y el R13 real: 100 solicitudes simultáneas sobre la caché vacía
    produjeron 1 descarga y 1 inferencia, todas con HTTP 200 y unos 9 s de latencia, sin crecer con el número de
    clientes.
- **Errores:**
  - Si el proveedor falla al refrescar, se usa la caché anterior **solo si aún cubre las horas pedidas**, con `stale=true` y un aviso con su antigüedad.
  - Si no hay caché utilizable, se responde «no disponible» (HTTP 503 en Senda).
  - El modo vivo nunca usa datos históricos.

## Caché en disco: política de almacenamiento (fase 5)

La caché vive en `~/.cache/andesguard-weather` (`ANDESGUARD_CACHE_DIR`), fuera del repositorio. Contiene tres tipos de
archivo `.npz` con metadatos y escritura atómica (temporal + `os.replace`):

| Archivo | Contenido | Tamaño medido | Cómo se reconstruye |
|---|---|---|---|
| `gfs_vivo_<clave>.npz` | Última descarga GFS válida de Open-Meteo (132 h) | 0,215 MB | Descarga (7 solicitudes, ~20 s) |
| `pred_<clave>.npz` vivo | Predicción R13 de esa descarga (132 h × 70 × 35 × 4, media y dispersión) | 9,6 MB | Inferencia (~8 s) |
| `pred_<clave>.npz` histórico | Predicción de un recorte de `test.npz` (192 h) | 14,1 MB | Inferencia (~8–10 s) |
| `gfs_archivo_<clave>.npz` | GFS histórico de Open-Meteo para fechas pasadas | ~0,2 MB por tramo | Descarga |

### Política

Se aplica al atender pronósticos (no en `/status`). Corre después de cada escritura nueva en disco y, como mucho, una vez
cada `ANDESGUARD_CACHE_MAINTENANCE_INTERVAL_S` (600 s). Tarda 1–3 ms con 3–5 archivos (medido) y nunca falla una solicitud.

1. **Protegidos (nunca se borran):**
   - El GFS vivo vigente. Es la última descarga válida: el servicio la sirve y, si Open-Meteo cae, es el respaldo que se
     entrega como `stale`. Una descarga nueva solo lo reemplaza (atómicamente) si pasó la validación.
   - La predicción de ese GFS.
   - Las predicciones que están en la caché de memoria.
   - Los archivos que algún hilo está leyendo o escribiendo.
2. **Temporales abandonados** (`.andesguard-*.tmp`, `tmp*.tmp`) con más de `ANDESGUARD_CACHE_TMP_MAX_AGE_S` (3600 s)
   sin cambios. Nunca los que este proceso está escribiendo.
3. **Archivos dañados** (no se puede leer su `__meta__`). También se descartan al intentar cargarlos, solo si siguen siendo
   el mismo archivo (mismo inodo, tamaño y mtime): otro proceso pudo haberlo reemplazado ya por uno sano.
4. **Obsoletos**, pasado un periodo de gracia de `ANDESGUARD_CACHE_GRACE_S` (600 s) desde su última escritura o lectura:
   - predicciones de **otra versión del modelo** (invalidación al cambiar pesos o registro; si el modelo no está
     disponible no se invalida nada);
   - predicciones vivo de un GFS que ya fue reemplazado (el servicio nunca vuelve a pedirlas);
   - GFS vivo con otra configuración de descarga (otra clave).
5. **Retención:** archivos prescindibles sin usar durante más de `ANDESGUARD_CACHE_RETENTION_DAYS` (7 días).
6. **Tamaño máximo** `ANDESGUARD_CACHE_MAX_MB` (512 MiB): si se supera, se borran prescindibles por último uso, el más
   antiguo primero (leer un archivo actualiza su mtime). Si solo quedan protegidos, no se borra nada y `/status` avisa
   con `cache_over_limit`.
   - **Si los protegidos solos superan el límite:** la caché queda por encima de 512 MiB hasta que dejen de estar
     protegidos (un GFS nuevo reemplaza al vigente, los bloques salen de la memoria o terminan las lecturas). Mientras
     tanto, el aviso `cache_over_limit` se mantiene y el porcentaje aparece en `cache.usage_pct`. Nunca se borran datos
     activos para cumplir el límite.
   - Con los valores por defecto es poco probable que ocurra: lo protegido suma ~10 MB del vivo más, como mucho, 8 bloques
     en memoria (~120 MB) **[estimación]**. Solo pasaría con un límite configurado muy bajo; es el caso que cubren las
     pruebas.

Solo se tocan archivos con los nombres de la tabla (`(gfs_vivo|gfs_archivo|pred)_<16 hex>.npz`) y temporales con el patrón del
almacén (`.andesguard-*.tmp`, `tmp*.tmp`, solo en esta carpeta, sin recursión y sin seguir enlaces simbólicos): nunca
datasets, checkpoints ni otros archivos que alguien deje en la carpeta. El mantenimiento se desactiva si la carpeta es
`/`, el home, el repositorio, `app/`, `data/` o `models/`, o está por encima de alguno de ellos.

### Justificación de los valores (mediciones reales del 2 dic 2026)

- **Vivo:** en régimen estable ocupa ~10 MB (1 GFS + 1 predicción). Cada corrida nueva (hasta 4 al día) genera otra
  predicción de 9,6 MB, pero la anterior queda obsoleta y se borra tras la gracia. Aunque los metadatos de corrida
  fallaran y se descargara cada 2 h, la vivo seguiría en ~10–20 MB.
- **Histórico:** cada recorte distinto ocupa 14,1 MB. `test.npz` admite ~30 días de inicio, y una ventana de 72 h
  puede caer en 2 recortes según la hora. El peor caso ronda 60 recortes (~840 MB): 512 MiB guardan ~35 recortes más
  la parte vivo, y el resto se recalcula en ~8–10 s si se vuelve a pedir. Además, en memoria se reutilizan los bloques
  que ya cubren la ventana (ver abajo), lo que reduce los recortes distintos.
- **7 días:** un recorte histórico sin consultas en una semana se considera abandonado. Los datos vivo nunca dependen
  de la retención: lo vigente está protegido y lo reemplazado es obsoleto.
- Estos límites son **de almacenamiento** y no tienen relación con el **refresco meteorológico** (`refresco_h` = 2 h),
  que decide cada cuánto se consulta si hay una corrida GFS nueva.
- En la primera ejecución sobre la caché real, el mantenimiento borró 2 archivos obsoletos (9,84 MB en 2,5 ms): una
  predicción vivo de un GFS reemplazado y un GFS de una configuración anterior.

### Garantías de concurrencia

- **Un proceso con varios hilos** (el servidor `ThreadingHTTPServer`):
  - Las escrituras son atómicas.
  - Un contador de uso bajo el mismo lock impide borrar un archivo mientras otro hilo lo lee o escribe.
  - El single-flight hace que una sola inferencia o descarga sirva a todas las solicitudes simultáneas.
  - Solo un hilo mantiene a la vez (los demás lo omiten sin esperar).
- **Varios procesos sobre la misma carpeta** (por ejemplo, varios workers):
  - Las escrituras siguen siendo atómicas (`os.replace`).
  - Un archivo dañado solo se descarta si nadie lo reemplazó.
  - Los temporales ajenos solo se borran tras 1 h sin cambios y los obsoletos tras la gracia.
  - En Linux, un archivo borrado mientras otro proceso lo lee sigue legible hasta que lo cierra.
  - **No** hay single-flight ni LRU compartidos: dos procesos pueden inferir el mismo bloque a la vez, y cada uno
    protege solo lo que él usa.
- **Fallos de escritura** (disco lleno, permisos): la solicitud se atiende igual con los datos en memoria. El temporal se
  elimina y el error queda en `metrics`/`recent_errors` de `/status`.

### Reutilización de bloques históricos solapados

Una ventana histórica cubierta con contexto completo por un bloque que ya está en memoria se sirve desde ese bloque, sin
inferir otro recorte. La predicción de una hora solo depende de su contexto GFS. Se verificó con el R13 sobre dos
recortes distintos: 129 horas comunes y diferencia máxima **0,0** en las cuatro variables. `/grid` histórico reutiliza
cualquier bloque en memoria que contenga la hora pedida (antes podía inferir un recorte nuevo por cada día).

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
- **Caché en disco:** resuelto en la fase 5 (política de almacenamiento, sección anterior).
- **Endpoints:** `/api/meteo/status` y `/puntos` (fase 3), `/grid` y `/sectores` (fase 4) se implementaron sobre este servicio; ver `docs/WEATHER_API.md`.
- **`README.md`:** dice que el ajuste de altitud está «desactivado». Ya no es cierto y debe corregirlo su responsable.
- **`requirements.txt`:** sigue sin fijar versiones (lo usan también entrenamiento y notebooks). El servicio tiene su propio archivo fijado, `requirements-weather.lock.txt` (fase 5).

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

4. **Dependencias**, en un entorno virtual fuera del repositorio (versiones exactas en `requirements-weather.lock.txt`,
   ver «Dependencias reproducibles»):

```bash
python3.13 -m venv ~/.venv-weather
```

```bash
~/.venv-weather/bin/pip install -r requirements-weather.lock.txt
```

5. **Referencia de la fase 1:**

```bash
~/.venv-weather/bin/python app/tests/weather/generar_golden.py
```

   El comando debe imprimir «Golden idéntico a la fase 1.».

6. **Pruebas:** ver la sección siguiente.

## Dependencias reproducibles

| Uso | Archivo | Contenido |
|---|---|---|
| **Servicio en producción** (`app/senderismo.py`, `app/weather/`) | `requirements-weather.lock.txt` | Versiones exactas: `torch==2.14.1+cpu`, `numpy==2.5.5`, `pandas==3.1.2`, `requests==2.34.2` y sus 15 transitivas. |
| Entrenamiento, notebooks y análisis | `requirements.txt` (sin cambios) | Mínimos sin fijar (`matplotlib`, `jupyter`, `torch` genérico…). Lo usan otros integrantes. |
| Pruebas | — | `unittest` de la biblioteca estándar y Node para `app/test_plan_senderismo.mjs`. Sin paquetes extra. |

- **Python:** 3.13.18 (el del contenedor). El README menciona 3.12. Torch 2.14.1 publica ruedas CPU para 3.13, y esa es
  la combinación verificada.
- **PyTorch CPU:** el archivo fijado declara `--extra-index-url https://download.pytorch.org/whl/cpu`. La rueda `+cpu`
  pesa ~196 MB; la de PyPI incluye CUDA y supera 2 GB.
- **pandas** se necesita aunque el servicio no lo importe directamente: lo usa `modelo_r6.py` en la cadena de carga del R13.
- **Verificación:** `pip check` sin conflictos en el entorno usado en las fases 1–5. La instalación en un venv
  nuevo con este archivo dio un `pip freeze` idéntico, y las 124 pruebas de ese momento pasaron con ese venv. Las ruedas salieron de la
  caché local de pip; la descarga desde cero no se probó. Ver `docs/WEATHER_BENCHMARKS.md` («Dependencias»). No se fijaron hashes (`--require-hashes`), porque
  no se verificaron.

## Ejecutar las pruebas

```bash
cd app && python -m unittest discover -s tests/weather -p "test_*.py"   # 194 pruebas (125 + 69 de test_modelos.py; 9 añadidas en la fase 6C)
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
