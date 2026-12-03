# AndesGuard AI · Mediciones del servicio meteorológico (fase 5)

Pruebas de rendimiento, concurrencia, compresión y estabilidad del servicio meteorológico (`app/weather/`), servido por
`python app/senderismo.py`. Todas las cifras de este documento fueron **medidas** el 2 de diciembre de 2026 en el
entorno remoto descrito abajo, salvo donde se indica expresamente otra cosa.

Cada resultado lleva una de estas etiquetas:

| Etiqueta | Significado |
|---|---|
| **[real]** | Servidor real, modelo R13 real y datos reales (`test.npz` o la caché GFS vivo descargada de Open-Meteo). |
| **[simulado]** | Servidor y modelo R13 reales, pero con el **proveedor GFS simulado** (datos de `test.npz` re-fechados a la hora actual y una demora fija). Se usa solo para la caché vacía, para no descargar de Open-Meteo bajo carga. |
| **[estimación]** | Cálculo a partir de mediciones, no medido directamente. |
| **[fase anterior]** | Medido en las fases 2–4 (ver `docs/INFERENCE.md` y `docs/WEATHER_API.md`). |

> **Lo que estas pruebas no son.** Los «clientes» son hilos de un proceso Python en la **misma máquina** que el
> servidor, conectados por loopback, que repiten solicitudes sin pausa. **100 clientes locales no equivalen a 100
> usuarios móviles reales**: un usuario real hace una solicitud cada muchos segundos, tiene latencia de red y ancho de
> banda limitado, y no comparte CPU con el servidor. Los resultados describen la capacidad de **un proceso** en **este**
> contenedor; no se extrapolan a otro hardware ni a una red pública.

## Entorno y metodología

| | |
|---|---|
| CPU | 4 vCPU Intel Xeon @ 2,30 GHz, 1 hilo por núcleo |
| Memoria | 16 GB, sin swap |
| Sistema | Linux 6.18.44 x86_64, glibc 2.39; `net.core.somaxconn` = 4096 |
| Python | 3.13.18 en venv `~/.venv-weather` |
| Dependencias | `requirements-weather.lock.txt`: torch 2.14.1+cpu, numpy 2.5.5, pandas 3.1.2, requests 2.34.2 |
| Servidor | `senderismo.Servidor` (`ThreadingHTTPServer`, un hilo por conexión, HTTP/1.0, cola de conexiones 128) |
| Modelo | Ensamble R13, `model_version` `r13-2a08b3eb4286`, `ANDESGUARD_TORCH_THREADS` = 4 (por defecto) |
| Disco de caché | `~/.cache/andesguard-weather` (real) o una carpeta temporal nueva por nivel (caché vacía) |

**Herramienta:** `app/tests/weather/carga_http.py` (solo biblioteca estándar).

- **Servidor:** arranca `senderismo.Servidor` en un subproceso con un puerto libre. Limpia las variables `ANDESGUARD_*`
  heredadas, de modo que mide la configuración por defecto salvo lo que se pase con `--env-servidor`.
- **Clientes:** abre N hilos que repiten solicitudes durante `--duracion` segundos (10 s por nivel; 5 s en la
  comparación de la cola de conexiones).
- **Niveles:** 1, 10, 25, 50 y 100 clientes, en orden creciente. La herramienta se detiene si el RSS del servidor supera
  `--max-rss-mb` (8000 MB) o si falla más del 5 % de las solicitudes de un nivel. Ningún nivel llegó a esos límites.
- **Datos registrados por nivel:**
  - solicitudes totales, completadas y fallidas, y códigos HTTP;
  - latencia mínima, media, p50, p95, p99 y máxima, y solicitudes por segundo;
  - RSS del servidor (muestreado cada 0,2 s y `VmHWM`) y CPU del servidor y del cliente;
  - bytes por respuesta en la red y del JSON;
  - variación de las métricas de `/api/meteo/status`: inferencias, descargas, aciertos de caché en memoria, por
    solapamiento y en disco, fallos, esperas a una inferencia en curso y solicitudes al proveedor.
- **Muestra:** entre 35 y 2480 solicitudes por nivel, según el escenario (columna «Solicitudes» del anexo).
- **Percentiles:** se calculan sobre todas las solicitudes del nivel. Con menos de 100 solicitudes, p99 coincide con el
  máximo.

### Escenarios

| Escenario | Solicitudes |
|---|---|
| `status` | `GET /api/meteo/status` |
| `puntos` | `POST /api/meteo/puntos`: 1–20 puntos aleatorios × 24–72 h, sobre el bloque precalentado |
| `grid` | `GET /api/meteo/grid`: IA y GFS, 5 variables, horas aleatorias del bloque |
| `sectores` | `POST /api/meteo/sectores`: 1–5 polígonos de 6–40 vértices × 24–72 h |
| `mixto` | 40 % `grid`, 30 % `puntos`, 15 % `sectores`, 15 % `status` |
| `ventanas` | `puntos` histórico con 6 inicios distintos (5, 9, 13, 17, 21 y 25 jul 2024, 12Z): bloques distintos |
| `grandes` | Mitad 100 puntos × 72 h (~1,8 MB) y mitad 50 sectores × 200 vértices × 72 h con celdas (~1,5 MB) |
| `frio` | **[simulado]** Caché vacía nueva por nivel: N solicitudes `puntos` vivo lanzadas a la vez con una barrera |

**Calentamiento:** los escenarios calientes (todos menos `frio`) se miden después de una primera solicitud que carga el
modelo y la predicción. No hubo **ninguna** solicitud a Open-Meteo durante las pruebas de carga.

### Comandos para reproducir

Desde la raíz del repositorio, con el venv activado (`. ~/.venv-weather/bin/activate`):

```bash
python app/tests/weather/carga_http.py --modo historico --escenarios status,puntos,grid,sectores,mixto,ventanas,grandes --clientes 1,10,25,50,100 --duracion 10 --salida carga_A.json
```

```bash
python app/tests/weather/carga_http.py --modo historico --escenarios grid,mixto,grandes --gzip --duracion 10 --salida carga_B.json
```

```bash
python app/tests/weather/carga_http.py --modo historico --escenarios ventanas --duracion 10 --salida carga_C.json
```

```bash
python app/tests/weather/carga_http.py --escenarios frio --clientes 1,10,25,50,100 --salida carga_D.json
```

```bash
python app/tests/weather/carga_http.py --modo vivo --escenarios mixto --gzip --duracion 10 --salida carga_E.json
```

```bash
python app/tests/weather/carga_http.py --compresion --salida compresion.json
```

- Las campañas A y B usaban la caché de memoria anterior (`ANDESGUARD_BLOCKS_IN_MEMORY` = 4). Para repetirlas
  exactamente, añade `--env-servidor ANDESGUARD_BLOCKS_IN_MEMORY=4`. La campaña C se ejecutó con 8 bloques, que ahora
  es el valor por defecto.
- La comparación de la cola de conexiones usa `--escenarios status,grid --duracion 5`. Para la cola anterior, añade la
  variable `CARGA_BACKLOG=5`.
- `--modo vivo` necesita un GFS vivo vigente en la caché. Si está vencido, la primera solicitud consultará Open-Meteo
  (una vez, con su control de cuota).

## Resultados principales

### 1. Cola de conexiones: problema encontrado y corregido **[real]**

`ThreadingHTTPServer` usa por defecto la cola de conexiones pendientes de `socketserver` (`request_queue_size` = **5**).
Con ráfagas de clientes, el kernel descartaba los SYN que no cabían. Los clientes no veían un error: esperaban a que TCP
retransmitiera (1, 3, 7, 15… s), lo que producía colas de latencia de segundos y conexiones reiniciadas.

`senderismo.py` ahora usa `Servidor` con `request_queue_size` = 128 (`ANDESGUARD_HTTP_BACKLOG`).

| Escenario | Clientes | Cola 5: p99 / máx (ms) | Cola 5: fallidas | Cola 128: p99 / máx (ms) | Cola 128: fallidas |
|---|---|---|---|---|---|
| status | 10 | 89,5 / 1 094 | 0 | 87,7 / 104,9 | 0 |
| status | 25 | 1 290,8 / 2 313,5 | 0 | 168,3 / 195,3 | 0 |
| status | 50 | 2 520,6 / 3 320,6 | 0 | 345,2 / 367,9 | 0 |
| status | 100 | 27 859 / 108 476 (10 sol/s) | 3 | 720,6 / 742,6 (161 sol/s) | 0 |
| grid | 50 | 2 707,8 / 7 717,7 | 0 | 282,8 / 290,7 | 0 |
| grid | 100 | 108 467 / 108 472 (10,7 sol/s) | 32 | 584,6 / 611,2 (198 sol/s) | 0 |

Hay una prueba de regresión: 60 clientes simultáneos contra `senderismo.Servidor`
(`test_operacion.TestHTTPOperacion`).

### 2. Capacidad con caché caliente, sin compresión (campaña A, histórico) **[real]**

Todas las respuestas fueron HTTP 200: **0 fallidas, 0 inferencias, 0 descargas, 0 solicitudes al proveedor**. La CPU
del servidor quedó en 96–116 % en todos los niveles. El proceso usa **~1 núcleo** por el GIL de Python: más clientes no
aumentan el rendimiento, solo alargan la cola.

| Escenario (bytes/resp.) | 1 cliente: sol/s · p99 | 10: sol/s · p99 | 25: sol/s · p99 | 50: sol/s · p99 | 100: sol/s · p50 · p99 (ms) |
|---|---|---|---|---|---|
| status (3,2 KB) | 215 · 7,8 | 175 · 90,8 | 178 · 191,7 | 168 · 375,0 | 163 · 596 · 729,5 |
| puntos (35,5 KB) | 117 · 15,0 | 101 · 165,5 | 105 · 307,8 | 107 · 552,8 | 104 · 918 · 1 124,3 |
| grid (14,8 KB) | 248 · 7,7 | 227 · 78,3 | 224 · 157,8 | 228 · 278,8 | 210 · 454 · 637,0 |
| sectores (24 KB) | 70 · 29,0 | 38 · 540,1 | 38 · 1 395 | 40 · 1 968,9 | 41 · 2 224 · 3 246,7 |
| mixto (19,5 KB) | 128 · 22,9 | 86 · 386,7 | 96 · 619,7 | 79 · 1 070,2 | 91 · 1 045 · 1 444,5 |
| grandes (~1,5 MB) | 3,8 · 583,9 | 2,3 · 8 921 (p95) | 2,4 · 23 989 | 2,4 · 49 969 | 2,4 · 39 242 · 43 408 |

- **sectores** es el endpoint más caro por solicitud (recorte de polígonos en Python puro). Con concurrencia baja a
  ~38–41 sol/s.
- **grandes:** cada respuesta cuesta ~0,4 s de CPU (extracción, recorte y serialización de ~1,5 MB). Un proceso atiende
  ~2,4 sol/s de este tipo; con 100 en cola, cada una espera ~40 s. Estas solicitudes están dentro de los límites
  permitidos (100 puntos, 50 sectores, 10 000 vértices), pero son poco frecuentes en el uso previsto.
- **Memoria:** 449,9 MB tras calentar (modelo y bloques); máximo 490 MB en status/puntos/grid/sectores y 1 431,5 MB de
  pico con `grandes` a 100 clientes (100 respuestas de ~1,5 MB en construcción a la vez).

### 3. Ventanas distintas y tamaño de la caché en memoria (campañas A y C) **[real]**

Seis ventanas históricas alternadas necesitan seis bloques de ~15 MB. Con la caché de memoria anterior de 4 bloques, las
solicitudes recargaban bloques desde disco y esperaban cargas en curso.

| Clientes | LRU 4: sol/s · p99 (ms) | LRU 4: aciertos disco / esperas | LRU 8: sol/s · p99 (ms) | LRU 8: aciertos disco / esperas |
|---|---|---|---|---|
| 1 | 24,3 · 104,5 | 97 / 0 | 148,8 · 12,0 | 0 / 0 |
| 10 | 85,8 · 484,8 | 47 / 234 | 112,3 · 184,0 | 0 / 0 |
| 25 | 100,9 · 1 016,4 | — / 296 | 112,2 · 388,1 | 0 / 0 |
| 50 | 102,6 · 1 727 | — / 339 | 114,0 · 588,3 | 0 / 0 |
| 100 | 100,3 · 2 438,6 | — / 385 | 106,9 · 1 110,7 | 0 / 0 |

RSS con LRU 4: 798–1 091 MB. Con LRU 8: 165–280 MB, porque el precalentamiento de esta campaña dejó los 6 bloques en
memoria y se evitó la carga repetida.

**Decisión:** `ANDESGUARD_BLOCKS_IN_MEMORY` pasa de 4 a **8** por defecto. Son ~120 MB como máximo de bloques históricos
de 192 h **[estimación: 8 × 15 MB]**, más el bloque vivo.

### 4. Caché vacía y single-flight (campaña D) **[simulado]**

En cada nivel se usó una carpeta de caché nueva y vacía y un proceso nuevo. Las N solicitudes vivo se lanzaron a la vez.
El proveedor GFS es simulado (demora de 2 s); el modelo R13, la inferencia y el servidor son reales.

| Clientes | Todas 200 | Descargas | Inferencias | Solicitudes al proveedor | Esperas a la inferencia en curso | p50 / máx (ms) | RSS pico (MB) |
|---|---|---|---|---|---|---|---|
| 1 | sí | 1 | 1 | 6 | 0 | 8 689 / 8 689 | 512,8 |
| 10 | sí | 1 | 1 | 6 | 7 | 9 466 / 9 481 | 475,6 |
| 25 | sí | 1 | 1 | 6 | 21 | 10 693 / 10 728 | 501,6 |
| 50 | sí | 1 | 1 | 6 | 44 | 9 521 / 9 591 | 509,1 |
| 100 | sí | 1 | 1 | 6 | 91 | 8 947 / 9 083 | 561,6 |

- Con 100 solicitudes simultáneas sobre la caché vacía hubo **1 descarga y 1 inferencia**. El resto esperó el mismo
  resultado.
- La latencia es la de carga del modelo + descarga simulada + inferencia (~9 s) y no crece con N.
- La latencia mínima de ~2 s corresponde a solicitudes que llegaron antes de que existiera el bloque y lo esperaron
  desde la descarga.
- CPU del servidor: ~250 % durante la inferencia (torch con 4 hilos).
- La descarga real de Open-Meteo tarda más que la simulada: 7 solicitudes con intervalo mínimo de 2 s, ~20 s
  **[fase anterior: 22,1 s de principio a fin en la fase 2]**.

### 5. Modo vivo con la caché real (campaña E) **[real]**

Escenario `mixto` con gzip, sobre el GFS vivo descargado de Open-Meteo a las 20:14 UTC y su predicción en disco.
**0 solicitudes al proveedor** (el GFS seguía vigente según el refresco por defecto de 2 h), 0 inferencias, 0 fallidas.

| Clientes | Solicitudes | sol/s | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 564 | 156,3 | 4,5 | 16,8 | 25,5 | 31,2 | 66,1 | 98 | 4 028 |
| 10 | 1 293 | 126,0 | 58,9 | 213,7 | 274,4 | 383,1 | 84,9 | 114 | 4 160 |
| 25 | 1 114 | 108,6 | 196,5 | 451,7 | 590,7 | 704,8 | 96,9 | 116 | 4 232 |
| 50 | 1 270 | 120,8 | 385,5 | 582,3 | 678,1 | 817,7 | 100,1 | 113 | 4 138 |
| 100 | 1 337 | 118,7 | 788,8 | 1 047,5 | 1 145,5 | 1 291,1 | 101,6 | 114 | 4 183 |

## Compresión GZIP

### Tamaño y coste de CPU por respuesta **[real]**

Medido en el proceso (`carga_http.py --compresion`, una ejecución a las 23:01 UTC; los tiempos varían ~±10 % entre
ejecuciones) sobre respuestas reales del servicio: la serialización JSON (`json.dumps`) y `gzip.compress` a varios niveles.

| Respuesta | JSON (bytes) | gzip 6 (bytes) | Ratio | CPU gzip 6 | Notas |
|---|---|---|---|---|---|
| `status` | 3 050 | 1 347 | 2,3× | 0,06 ms | |
| `puntos` 1 punto × 24 h | 7 534 | 1 713 | 4,4× | 0,09 ms | |
| `puntos` 100 puntos × 72 h | 1 843 583 | 230 130 | 8,0× | 24,7 ms | Serialización 18,1 ms. gzip 1: 317 330 bytes en 7,7 ms; gzip 9: 212 825 bytes en 122,2 ms |
| `grid` IA (70 × 35) | 17 421 | 6 245 | 2,8× | 0,79 ms | |
| `grid` GFS (17 × 13) | 2 490 | 1 056 | 2,4× | 0,06 ms | |
| `sectores` 10 × 24 h | 75 144 | 12 283 | 6,1× | 1,05 ms | |
| `sectores` 50 × 72 h, con celdas | 1 576 707 | 219 293 | 7,2× | 24,8 ms | Serialización 18 ms |
| `sectores` 50 × 72 h, sin celdas | 1 057 496 | 152 242 | 6,9× | 15,6 ms | |
| `/api/pronostico/<ruta>` | 65 044 | 7 436 | 8,7× | 1,03 ms | |

- El coste de gzip 6 es del mismo orden que la serialización JSON y muy inferior al de construir la respuesta (sectores
  grandes, ~0,4 s).
- gzip 9 ahorra un 7 % más que gzip 6 a 5 veces su coste. gzip 1 es 3 veces más rápido, pero produce un 38 % más de
  bytes.

### Efecto bajo carga (campaña B frente a A) **[real]**

| Escenario | Sin gzip: bytes/resp. · sol/s (100 cl.) · p99 | gzip 6: bytes/resp. · sol/s (100 cl.) · p99 | gzip 1 |
|---|---|---|---|
| grid | 14,8 KB · 209,7 · 637,0 ms | 5,2 KB · 226,1 · 515,1 ms | — |
| mixto | 19,5 KB · 91,4 · 1 444,5 ms | ~4,1 KB · 94,8 · 1 396,5 ms | — |
| grandes | ~1,5 MB · 2,4 · 43 408 ms | ~197 KB · 2,5 · 55 086 ms | ~269 KB; 2,3–2,6 sol/s (1–25 cl.) |

- Con gzip 6, el rendimiento por proceso queda **igual** (dentro de la variación entre ejecuciones): la CPU que cuesta
  comprimir se compensa con menos escritura en el socket. Los bytes transmitidos bajan **3–8 veces**.
- Para clientes móviles reales, con ancho de banda limitado, el ahorro de bytes es el beneficio principal. En loopback
  no se nota.
- Con gzip 1 en `grandes` no hubo ganancia de rendimiento, así que el nivel por defecto se queda en **6**.
- En la campaña B, el RSS fue menor que en la A (71–86 MB en grid y 129–733 MB en grandes, frente a 490 y 1 431 MB).
  Pero la campaña B no precalentó las 6 ventanas: **no se atribuye esa diferencia a gzip**.

**Decisión:** gzip activo por defecto (`ANDESGUARD_GZIP` = true), nivel 6, mínimo 1024 bytes. Solo se aplica si el
cliente envía `Accept-Encoding: gzip`. Los clientes que no lo envían reciben exactamente lo mismo que antes (lo verifican
pruebas automáticas).

## Validación real con Open-Meteo **[real]**

Se hicieron dos ejecuciones de `validar_vivo` (script de la fase 5, fuera del repositorio), ambas con la configuración por
defecto (refresco de 2 h) y la caché real, sin forzar descargas.

### Primera ejecución: 2 dic 2026, 22:47 UTC (corrida sin cambios, renovación sin descarga)


- **Estado inicial:** el GFS vivo se había descargado a las 20:14:04Z (antigüedad 2,55 h) y necesitaba refrescarse.
- **Comprobación de corrida:** el servicio consultó los metadatos de Open-Meteo (`ncep_gfs025` y `ncep_gfs013`): la
  corrida seguía siendo **2026-12-02T12:00Z**, la misma del GFS guardado.
- **Resultado:** **renovó sin descargar**: 2 solicitudes de metadatos, **0 descargas** y **0 inferencias**. La corrida de
  18Z aún no estaba publicada, así que no se forzó ninguna descarga.
- **Verificación:** `verified_at` 22:47:21Z, `valid_until` 2026-12-03T05:00Z, 79 h servibles desde ese momento.
- **Datos del bloque:**
  - Grid IA 70 × 35 con ejes ascendentes y 0 valores nulos; GFS 17 × 13 con latitudes nativas de norte a sur, servidas
    ascendentes.
  - RH 30,7–100 %, viento 0,16–11,72 m/s, `hypot(u, v)` coherente con `wind_speed_mps` (6,42 frente a 6,43).
  - Valor en Huaraz igual en `grid` y en `puntos`: 15,91 °C.
  - Sectores: Huaraz completo (36 celdas), sector parcial con cobertura 48,89 %.
- **Mismo bloque para todos:** `status`, `puntos`, `grid`, `sectores` y `/api/pronostico/<ruta>?modo=vivo` usaron el
  mismo GFS y la misma predicción, sin inferencias adicionales.

| Llamada (proceso nuevo) | Tiempo | Detalle |
|---|---|---|
| `status` | 0,128 s | No infiere ni descarga |
| `puntos` (primera) | 2,668 s | Incluye la consulta de metadatos de corrida y la carga de la predicción desde disco |
| `grid` IA (5 variables) / GFS | 3 ms / 1 ms | |
| `sectores` | 19 ms | |
| `pronostico` laguna69 / churup | 1,031 s / 10 ms | La primera interpola el campo para Senda |

- **Memoria:** RSS 292 MB al final.
- **Mantenimiento de la caché:** borró 2 obsoletos (9,84 MB en 2,5 ms): una predicción vivo de un GFS ya reemplazado y
  un GFS de una configuración de descarga anterior.

### Segunda ejecución: 3 dic 2026, 00:50 UTC (corrida nueva, descarga real)

La ejecución empezó al vencer el refresco de 2 h (el GFS se había verificado a las 22:47). Open-Meteo ya publicaba la
corrida **18Z de `ncep_gfs013`**; `ncep_gfs025` seguía en 12Z. Como la corrida cambió, el servicio descargó el GFS una
vez e hizo una inferencia.

| Dato | Valor |
|---|---|
| Solicitudes a Open-Meteo | 7 (metadatos de corrida + descarga), **0 HTTP 429, 0 reintentos**, estado del proveedor `ok` |
| Descargas / inferencias | **1 / 1** (132 h; carga del modelo 0,55 s, inferencia 9,23 s) |
| Duración de la descarga | **153,49 s** (en la fase 2 fueron ~20 s; esta vez las respuestas de Open-Meteo tardaron mucho más; no se indagó la causa para no hacer más solicitudes) |
| Corrida | `ncep_gfs025` 2026-12-02T12:00Z, `ncep_gfs013` 2026-12-02T18:00Z |
| Descargado / verificado | 2026-12-03T00:52:58Z |
| Periodo del GFS | 2026-12-01T12:00Z a 2026-12-06T23:00Z |
| Válido hasta | 2026-12-03T09:00Z (antes 05:00Z), 81 h servibles desde ese momento |
| Caché en disco al final | 12 archivos, 145,95 MB (27,2 % de 512 MiB). La predicción del GFS anterior queda obsoleta y se borra pasada la gracia de 600 s |
| RSS final | 476,6 MB (incluye el modelo cargado) |

**Solicitudes durante la descarga.** El script lanza las llamadas en serie. Las que llegaron mientras se descargaba el GFS
esperaron el máximo configurado (20 s). Después recibieron el **GFS anterior** (12Z, descargado a las 20:14) con
`stale: true` y su aviso, todas con HTTP 200:

| Llamada | Tiempo | Bloque servido |
|---|---|---|
| `puntos` (primera; inicia la descarga) | 23,06 s | Anterior, `stale` (≈3 s de comprobación de la corrida + 20 s de espera) |
| `grid` IA × 5 variables y `grid` GFS | 20,0 s cada una | Anterior, `stale` |
| `sectores` | 34,6 s | **Nuevo**: esperó el final de la descarga (~13 s), la carga del modelo y la inferencia |
| `pronostico` laguna69 / churup (`modo=vivo`) | 13 ms / 7 ms | Nuevo, en memoria |
| `puntos` repetido | 3 ms | Nuevo, en memoria |

- **Comprobaciones sobre los datos servidos:**
  - grid IA 70 × 35, ejes ascendentes, 0 nulos, T 3,93–25,42 °C a las 00Z;
  - GFS 17 × 13, latitudes de norte a sur, 0 nulos;
  - RH 29,18–100 %, viento 0,21–3,62 m/s, y en la celda de Huaraz `hypot(u, v)` = `wind_speed_mps` = 2,0;
  - Huaraz con el mismo valor en `grid` y en `puntos` (7,81 °C, ambos del bloque anterior);
  - sectores: Huaraz completo (36 celdas) y el sector parcial con 48,89 % de cobertura (bloque nuevo).
- **Una descarga y una inferencia** para todas las consultas. Con el bloque nuevo ya listo, `sectores`, `pronostico` y
  `puntos` lo reutilizaron sin inferir de nuevo.
- **Problema encontrado y corregido:** cada solicitud que dejaba de esperar la descarga (`TimeoutError` del
  single-flight) se registraba en `/status` como error del proveedor, y su aviso decía «el proveedor no respondió».
  Esta ejecución dejó 7 «errores» falsos en `recent_errors` mientras la descarga avanzaba sin problemas.
  - Ahora no se registran como error y el aviso dice «se está descargando un GFS más reciente».
  - Hay un contador nuevo: `metrics.live_gfs_cache.stale_while_downloading`.
  - Prueba: `test_espera_agotada_durante_descarga_no_es_error_del_proveedor`.
  - La corrección se verificó con esa prueba (el GFS ya se había descargado) y no con otra ejecución en vivo, para no
    forzar descargas.

## Caché en disco: tamaño y política

| Archivo | Tamaño medido |
|---|---|
| GFS vivo (132 h) | 0,215 MB |
| Predicción vivo (132 h × 70 × 35 × 4, media y dispersión) | 9,6 MB |
| Predicción histórica (192 h) | 14,06 MB |

- **Al empezar la fase 5:** 5 archivos, 33,7 MB.
- **Tras todas las campañas:** 1 GFS vivo, su predicción y 9 predicciones históricas de las ventanas de prueba, dentro
  del límite de 512 MiB y de la retención de 7 días.
- **Duración del mantenimiento:** 1–3 ms con 3–5 archivos.
- **Por qué 512 MiB y 7 días:** ver `docs/INFERENCE.md` («Caché en disco: política de almacenamiento»). En resumen, la
  parte vivo ocupa ~10 MB en régimen estable. La histórica, en el peor caso, ~60 recortes × 14 MB ≈ 840 MB
  **[estimación]**: 512 MiB conservan ~35 recortes, y el resto se recalcula en ~8–10 s.

## Dependencias

- **Entorno de trabajo:** `pip freeze` del venv `~/.venv-weather` → `requirements-weather.lock.txt`. `pip check`: sin
  conflictos.
- **Instalación limpia verificada [real]:**
  1. Se creó un venv nuevo (`python3.13 -m venv`) en una carpeta temporal y se ejecutó
     `pip install -r requirements-weather.lock.txt`.
  2. Para no repetir la descarga de ~196 MB de torch, la instalación se vigiló: se habría abortado si pip empezaba a
     descargar la rueda de torch. pip resolvió las versiones con los dos índices y usó las ruedas de su caché local
     («Using cached», incluida `torch-2.14.1+cpu`).
  3. Resultado: instalación correcta, `pip check` sin conflictos, `pip freeze` **idéntico** al del entorno de trabajo, y
     las 124 pruebas que había entonces pasaron con ese venv (47 s). El venv temporal se borró después.
- **Lo que no se verificó:** la instalación en una máquina **sin** caché de pip (descarga real de todas las ruedas), y
  los hashes de las ruedas.

## Pruebas automáticas **[real]**

| Suite | Resultado |
|---|---|
| `python -m unittest discover -s tests/weather -p 'test_*.py'` (en `app/`) | **125 pruebas, 125 OK, 0 fallidas, 0 omitidas** (94 de fases anteriores + 31 nuevas en `test_operacion.py`), ~47 s |
| `python test_riesgo.py` | OK |
| `node --test test_plan_senderismo.mjs` | 6/6 OK |

Las pruebas nuevas (`app/tests/weather/test_operacion.py`) cubren:

- **Caché en disco:** límites de tamaño y retención, protección de datos activos y en uso, temporales abandonados,
  archivos dañados y escrituras concurrentes.
- **Fallos:** preservación del GFS si cae el proveedor tras un reinicio, re-descarga de un GFS dañado, fallo de
  escritura sin romper la solicitud, carpeta insegura e invalidación por versión del modelo.
- **HTTP:** gzip y clientes sin compresión, cola de conexiones con 60 clientes, e integración de los 4 endpoints con
  métricas.
- **Contrato:** estabilidad del contrato de `/status`, errores saneados y modelo no disponible (503).

## Problemas encontrados y corregidos en la fase 5

1. **Cola de conexiones de 5** en `ThreadingHTTPServer`: latencias de 1–108 s y conexiones reiniciadas con ráfagas.
   Corregido: `senderismo.Servidor`, cola de 128.
2. **Caché de memoria de 4 bloques:** se vaciaba y recargaba al alternar 6 ventanas históricas. Corregido: 8 por
   defecto.
3. **`/grid` histórico inferiendo recortes nuevos** por cada día aunque la hora ya estuviera en memoria. Corregido:
   reutiliza bloques solapados (verificado bit a bit con el R13: 129 horas comunes, diferencia 0,0).
4. **Fallo del modelo durante la inferencia → HTTP 500 genérico.** Ahora es 503 `model_unavailable`, y queda registrado
   en `metrics` y `recent_errors`.
5. **`/status` exponía la ruta absoluta de la caché** fuera del home. Ahora usa `~/…` o solo el nombre. Los mensajes de
   error se sanean (sin rutas del repositorio ni del home).
6. **Esperas a una descarga en curso registradas como errores del proveedor** (encontrado en la validación en vivo):
   7 «errores» falsos durante una descarga de 153 s. Corregido (ver «Validación real con Open-Meteo»).
7. **Caché en disco sin límite:** crecía con cada corrida GFS y cada recorte histórico. Ahora tiene la política de la
   sección anterior.

## Limitaciones y pendientes

- **Un proceso ≈ 1 núcleo (GIL):** 100–250 sol/s en endpoints ligeros, ~40 en sectores y ~2,5 en solicitudes grandes.
  Para escalar hay que usar varios procesos detrás de un proxy. Cada proceso tiene su propia caché en memoria y su
  single-flight, así que N procesos pueden hacer hasta N inferencias del mismo bloque. La caché en disco sí es segura
  entre procesos (ver `docs/INFERENCE.md`).
- **Sin mediciones con clientes remotos reales**, red móvil, TLS ni proxy inverso.
- **Caché vacía solo con proveedor simulado:** no se hicieron pruebas de carga contra Open-Meteo, por norma.
- **HTTP/1.0 sin keep-alive:** cada solicitud abre una conexión TCP nueva.
- **CORS** sin configurar (mismo origen). Si el frontend se despliega en otro dominio, hay que configurar orígenes
  explícitos.
- **Lock sin hashes:** `requirements-weather.lock.txt` no tiene hashes, y no se probó la instalación sin caché de pip.

## Recomendaciones de despliegue

1. Mantener los valores por defecto medidos: gzip activo (nivel 6, mínimo 1 KB), cola de conexiones de 128, 8 bloques en
   memoria, caché de 512 MiB / 7 días y refresco GFS de 2 h.
2. Reservar ~600 MB de RAM por proceso en uso normal, y hasta ~1,5 GB si se esperan muchas solicitudes grandes
   simultáneas (pico medido: 1 431,5 MB con 100 solicitudes de ~1,5 MB a la vez).
3. Poner delante un proxy inverso (TLS, keep-alive, límite de solicitudes por cliente). Considerar limitar la
   concurrencia de solicitudes grandes (100 puntos o 50 sectores × 72 h), que cuestan ~0,4 s de CPU cada una.
4. Antes de usar varios procesos, compartir la caché en disco (ya es segura) y asumir inferencias duplicadas al
   arrancar; o precalentar el bloque vivo en un solo proceso.
5. Vigilar `/api/meteo/status`: `cache.usage_pct`, el aviso `cache_over_limit`, `metrics.failed_inferences`,
   `provider.state` y `recent_errors`.

## Anexo: tablas completas

Generadas a partir de los JSON de `carga_http.py`. Latencias en ms. «Bytes/resp. (red)» son los bytes recibidos
(comprimidos si hay gzip). «Aciertos caché» son las variaciones de las métricas de `/status` durante el nivel; «—» indica
que esa versión de la herramienta no registraba el campo.

- Las tablas `backlog5`/`backlog128` corresponden a la comparación de la cola de conexiones.
- Las campañas A y B usaban la caché de memoria de 4 bloques; `carga_C_ventanas8`, 8 bloques.
- En `backlog5`, `grid` con 1 cliente incluye la primera inferencia del proceso (10,6 s).

### `backlog5`
| Escenario | Clientes | Solicitudes | Fallidas | Códigos | sol/s | mín | media | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) | Inferencias | Descargas | Aciertos caché (mem / solap. / disco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| status | 1 | 1024 | 0 | 200: 1024 | 204,6 | 3,7 | 4,9 | 4,3 | 6,8 | 8,4 | 13,7 | 69,8 | 96,3 | 3182 | 0 | 0 | 0 / — / 0 |
| status | 10 | 920 | 0 | 200: 920 | 167,1 | 20,3 | 55,3 | 46,1 | 71,1 | 89,5 | 1 094,0 | 72,0 | 97,9 | 3182 | 0 | 0 | 0 / — / 0 |
| status | 25 | 964 | 0 | 200: 964 | 160,4 | 18,9 | 137,3 | 52,4 | 1 063,7 | 1 290,8 | 2 313,5 | 72,2 | 90,8 | 3183 | 0 | 0 | 0 / — / 0 |
| status | 50 | 1039 | 0 | 200: 1039 | 173,0 | 18,6 | 257,9 | 52,8 | 1 506,4 | 2 520,6 | 3 320,6 | 72,7 | 93,6 | 3183 | 0 | 0 | 0 / — / 0 |
| status | 100 | 1084 | 3 | 200: 1081, error:ConnectionResetError: 3 | 10,0 | 9,5 | 1 250,5 | 56,7 | 3 099,3 | 27 859,1 | 108 476,3 | 72,8 | 5,4 | 3174 | 0 | 0 | 0 / — / 0 |
| grid | 1 | 10 | 0 | 200: 10 | 0,9 | 1,3 | 1 065,9 | 4,7 | 10 622,5 | 10 622,5 | 10 622,5 | 516,1 | 328,0 | 15190 | 1 | 0 | 7 / — / 0 |
| grid | 10 | 1094 | 0 | 200: 1094 | 182,1 | 3,7 | 46,5 | 48,8 | 73,1 | 81,6 | 1 046,1 | 497,6 | 96,2 | 14430 | 0 | 0 | 845 / — / 0 |
| grid | 25 | 1075 | 0 | 200: 1075 | 179,0 | 2,3 | 121,7 | 55,7 | 1 027,6 | 1 294,4 | 2 140,7 | 499,0 | 98,1 | 14971 | 0 | 0 | 865 / — / 0 |
| grid | 50 | 1037 | 0 | 200: 1037 | 133,7 | 5,5 | 269,9 | 68,7 | 1 266,4 | 2 707,8 | 7 717,7 | 499,6 | 76,8 | 15116 | 0 | 0 | 843 / — / 0 |
| grid | 100 | 1164 | 32 | 200: 1132, error:ConnectionResetError: 32 | 10,7 | 3,3 | 3 738,1 | 63,0 | 4 439,1 | 108 467,6 | 108 471,9 | 499,7 | 5,7 | 14677 | 0 | 0 | 919 / — / 0 |

Precalentamiento: {"primera": 200, "segundos": 0.16}

RSS tras precalentar (MB): 69.6

RSS pico del servidor (MB): 561.6

### `backlog128`
| Escenario | Clientes | Solicitudes | Fallidas | Códigos | sol/s | mín | media | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) | Inferencias | Descargas | Aciertos caché (mem / solap. / disco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| status | 1 | 1167 | 0 | 200: 1167 | 233,2 | 3,7 | 4,3 | 4,0 | 5,9 | 6,6 | 10,0 | 73,6 | 96,9 | 3182 | 0 | 0 | 0 / — / 0 |
| status | 10 | 944 | 0 | 200: 944 | 179,6 | 10,9 | 53,3 | 51,6 | 76,3 | 87,7 | 104,9 | 74,0 | 102,8 | 3182 | 0 | 0 | 0 / — / 0 |
| status | 25 | 976 | 0 | 200: 976 | 185,6 | 36,8 | 129,6 | 130,0 | 154,0 | 168,3 | 195,3 | 74,2 | 104,2 | 3183 | 0 | 0 | 0 / — / 0 |
| status | 50 | 954 | 0 | 200: 954 | 181,5 | 9,0 | 268,3 | 266,9 | 324,6 | 345,2 | 367,9 | 74,2 | 106,9 | 3183 | 0 | 0 | 0 / — / 0 |
| status | 100 | 928 | 0 | 200: 928 | 161,2 | 61,2 | 565,1 | 582,5 | 700,7 | 720,6 | 742,6 | 75,3 | 103,2 | 3183 | 0 | 0 | 0 / — / 0 |
| grid | 1 | 1283 | 0 | 200: 1283 | 256,4 | 0,8 | 3,9 | 4,1 | 6,1 | 6,6 | 14,4 | 75,8 | 95,7 | 14937 | 0 | 0 | 1029 / — / 0 |
| grid | 10 | 1146 | 0 | 200: 1146 | 218,1 | 3,1 | 43,7 | 47,1 | 70,9 | 82,7 | 100,4 | 83,9 | 110,8 | 14483 | 0 | 0 | 889 / — / 0 |
| grid | 25 | 1153 | 0 | 200: 1153 | 219,4 | 19,9 | 109,6 | 110,6 | 147,6 | 166,3 | 187,2 | 88,4 | 112,7 | 14852 | 0 | 0 | 919 / — / 0 |
| grid | 50 | 1111 | 0 | 200: 1111 | 211,4 | 8,5 | 230,7 | 237,7 | 270,3 | 282,8 | 290,7 | 88,5 | 115,3 | 14982 | 0 | 0 | 893 / — / 0 |
| grid | 100 | 1088 | 0 | 200: 1088 | 197,6 | 21,5 | 481,8 | 503,8 | 559,8 | 584,6 | 611,2 | 88,5 | 113,9 | 15142 | 0 | 0 | 888 / — / 0 |

Precalentamiento: {"primera": 200, "segundos": 0.17}

RSS tras precalentar (MB): 73.6

RSS pico del servidor (MB): 88.5

### `carga_A_historico`
| Escenario | Clientes | Solicitudes | Fallidas | Códigos | sol/s | mín | media | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) | Inferencias | Descargas | Aciertos caché (mem / solap. / disco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| status | 1 | 2155 | 0 | 200: 2155 | 215,3 | 3,7 | 4,6 | 4,3 | 6,8 | 7,8 | 16,4 | 449,8 | 96,3 | 3193 | 0 | 0 | 0 / — / 0 |
| status | 10 | 1798 | 0 | 200: 1798 | 175,3 | 25,5 | 55,7 | 54,4 | 79,1 | 90,8 | 136,3 | 451,0 | 107,3 | 3193 | 0 | 0 | 0 / — / 0 |
| status | 25 | 1824 | 0 | 200: 1824 | 177,7 | 35,2 | 138,0 | 135,6 | 174,6 | 191,7 | 226,9 | 458,9 | 108,2 | 3193 | 0 | 0 | 0 / — / 0 |
| status | 50 | 1720 | 0 | 200: 1720 | 167,6 | 12,7 | 294,3 | 293,5 | 348,8 | 375,0 | 412,5 | 458,9 | 110,7 | 3193 | 0 | 0 | 0 / — / 0 |
| status | 100 | 1755 | 0 | 200: 1755 | 163,1 | 46,9 | 585,9 | 596,3 | 677,3 | 729,5 | 777,7 | 459,0 | 107,5 | 3194 | 0 | 0 | 0 / — / 0 |
| puntos | 1 | 1168 | 0 | 200: 1168 | 116,7 | 5,3 | 8,5 | 8,3 | 12,8 | 15,0 | 22,5 | 460,5 | 98,1 | 35944 | 0 | 0 | 1168 / — / 0 |
| puntos | 10 | 1032 | 0 | 200: 1032 | 100,6 | 42,1 | 97,4 | 95,5 | 137,5 | 165,5 | 207,0 | 470,0 | 108,1 | 35580 | 0 | 0 | 1032 / — / 0 |
| puntos | 25 | 1077 | 0 | 200: 1077 | 105,0 | 65,8 | 234,7 | 234,3 | 282,1 | 307,8 | 358,9 | 474,0 | 109,3 | 35791 | 0 | 0 | 1077 / — / 0 |
| puntos | 50 | 1125 | 0 | 200: 1125 | 107,1 | 51,4 | 455,1 | 458,0 | 521,7 | 552,8 | 582,8 | 477,5 | 109,5 | 35196 | 0 | 0 | 1125 / — / 0 |
| puntos | 100 | 1140 | 0 | 200: 1140 | 103,5 | 104,4 | 913,0 | 918,1 | 1 093,7 | 1 124,3 | 1 149,7 | 490,2 | 108,6 | 35410 | 0 | 0 | 1140 / — / 0 |
| grid | 1 | 2480 | 0 | 200: 2480 | 247,7 | 0,8 | 4,0 | 4,2 | 6,6 | 7,7 | 17,2 | 490,0 | 96,2 | 14894 | 0 | 0 | 1985 / — / 0 |
| grid | 10 | 2327 | 0 | 200: 2327 | 226,8 | 2,4 | 43,0 | 46,9 | 67,0 | 78,3 | 103,5 | 490,3 | 113,7 | 14748 | 0 | 0 | 1843 / — / 0 |
| grid | 25 | 2301 | 0 | 200: 2301 | 224,3 | 28,5 | 109,3 | 111,9 | 144,6 | 157,8 | 177,1 | 490,4 | 114,4 | 14713 | 0 | 0 | 1815 / — / 0 |
| grid | 50 | 2338 | 0 | 200: 2338 | 227,9 | 17,9 | 215,9 | 217,4 | 259,4 | 278,8 | 303,5 | 490,4 | 115,5 | 14900 | 0 | 0 | 1869 / — / 0 |
| grid | 100 | 2256 | 0 | 200: 2256 | 209,7 | 10,4 | 454,9 | 454,1 | 584,6 | 637,0 | 655,9 | 490,4 | 113,9 | 14843 | 0 | 0 | 1798 / — / 0 |
| sectores | 1 | 703 | 0 | 200: 703 | 70,2 | 6,8 | 14,1 | 13,3 | 23,6 | 29,0 | 41,0 | 491,3 | 96,1 | 23881 | 0 | 0 | 703 / — / 0 |
| sectores | 10 | 389 | 0 | 200: 389 | 37,9 | 50,6 | 258,4 | 253,4 | 442,7 | 540,1 | 581,7 | 497,8 | 110,0 | 24679 | 0 | 0 | 389 / — / 0 |
| sectores | 25 | 394 | 0 | 200: 394 | 37,5 | 137,8 | 647,0 | 630,8 | 1 108,6 | 1 395,0 | 1 533,0 | 508,8 | 110,4 | 24801 | 0 | 0 | 394 / — / 0 |
| sectores | 50 | 446 | 0 | 200: 446 | 39,6 | 151,1 | 1 214,2 | 1 237,4 | 1 769,2 | 1 968,9 | 2 301,0 | 524,4 | 113,4 | 23760 | 0 | 0 | 446 / — / 0 |
| sectores | 100 | 503 | 0 | 200: 503 | 41,0 | 209,5 | 2 209,1 | 2 224,4 | 3 000,3 | 3 246,7 | 3 467,3 | 529,9 | 111,5 | 22977 | 0 | 0 | 503 / — / 0 |
| mixto | 1 | 1277 | 0 | 200: 1277 | 127,6 | 0,9 | 7,8 | 6,8 | 16,6 | 22,9 | 32,5 | 529,0 | 96,9 | 19538 | 0 | 0 | 903 / — / 0 |
| mixto | 10 | 878 | 0 | 200: 878 | 85,6 | 2,8 | 114,1 | 87,1 | 295,2 | 386,7 | 534,4 | 535,3 | 109,2 | 20369 | 0 | 0 | 635 / — / 0 |
| mixto | 25 | 981 | 0 | 200: 981 | 95,6 | 10,0 | 259,1 | 227,6 | 489,7 | 619,7 | 774,7 | 535,5 | 111,5 | 19881 | 0 | 0 | 706 / — / 0 |
| mixto | 50 | 852 | 0 | 200: 852 | 79,2 | 16,1 | 603,6 | 573,3 | 932,8 | 1 070,2 | 1 266,9 | 535,5 | 110,9 | 19012 | 0 | 0 | 596 / — / 0 |
| mixto | 100 | 1029 | 0 | 200: 1029 | 91,4 | 103,8 | 1 030,0 | 1 045,3 | 1 322,3 | 1 444,5 | 1 565,2 | 535,6 | 111,6 | 19085 | 0 | 0 | 716 / — / 0 |
| ventanas | 1 | 249 | 0 | 200: 249 | 24,3 | 5,1 | 40,3 | 9,2 | 94,5 | 104,5 | 116,7 | 610,6 | 96,7 | 12486 | 0 | 0 | 152 / — / 97 |
| ventanas | 10 | 880 | 0 | 200: 880 | 85,8 | 5,6 | 114,5 | 63,5 | 391,7 | 484,8 | 581,9 | 797,8 | 134,2 | 12250 | 0 | 0 | 599 / — / 47 |
| ventanas | 25 | 1035 | 0 | 200: 1035 | 100,9 | 5,3 | 242,6 | 146,5 | 841,2 | 1 016,4 | 1 124,8 | 970,5 | 125,5 | 11976 | 0 | 0 | 715 / — / 24 |
| ventanas | 50 | 1053 | 0 | 200: 1053 | 102,6 | 6,2 | 477,9 | 313,1 | 1 467,6 | 1 727,0 | 2 030,7 | 1 040,0 | 123,0 | 11817 | 0 | 0 | 699 / — / 15 |
| ventanas | 100 | 1104 | 0 | 200: 1104 | 100,3 | 121,0 | 963,7 | 740,8 | 2 163,0 | 2 438,6 | 2 696,3 | 1 091,0 | 120,7 | 11932 | 0 | 0 | 707 / — / 12 |
| grandes | 1 | 39 | 0 | 200: 39 | 3,8 | 75,1 | 254,3 | 117,5 | 530,9 | 583,9 | 583,9 | 1 100,0 | 95,7 | 1500930 | 0 | 0 | 39 / — / 0 |
| grandes | 10 | 35 | 0 | 200: 35 | 2,3 | 192,4 | 3 856,6 | 543,5 | 8 921,4 | 8 953,0 | 8 953,0 | 1 157,3 | 114,9 | 1461769 | 0 | 0 | 35 / — / 0 |
| grandes | 25 | 60 | 0 | 200: 60 | 2,4 | 275,7 | 10 004,4 | 1 518,2 | 23 955,8 | 23 989,0 | 23 989,0 | 1 254,4 | 117,5 | 1516047 | 0 | 0 | 60 / — / 0 |
| grandes | 50 | 122 | 0 | 200: 122 | 2,4 | 247,2 | 20 422,7 | 3 006,0 | 49 635,5 | 49 969,1 | 50 203,8 | 1 431,9 | 121,9 | 1521416 | 0 | 0 | 122 / — / 0 |
| grandes | 100 | 103 | 0 | 200: 103 | 2,4 | 629,4 | 38 204,6 | 39 242,0 | 43 041,3 | 43 408,2 | 43 477,9 | 1 411,5 | 120,2 | 1507779 | 0 | 0 | 103 / — / 0 |

Precalentamiento: {"primera": 200, "segundos": 0.18}

Precalentamiento de ventanas: [{"inicio": "2024-07-05T12:00:00+00:00", "http": 200, "segundos": 12.1}, {"inicio": "2024-07-09T12:00:00+00:00", "http": 200, "segundos": 10.29}, {"inicio": "2024-07-13T12:00:00+00:00", "http": 200, "segundos": 8.72}, {"inicio": "2024-07-17T12:00:00+00:00", "http": 200, "segundos": 8.62}, {"inicio": "2024-07-21T12:00:00+00:00", "http": 200, "segundos": 9.94}, {"inicio": "2024-07-25T12:00:00+00:00", "http": 200, "segundos": 9.06}]

RSS tras precalentar (MB): 449.9

RSS pico del servidor (MB): 1431.5

### `carga_B_gzip6`
| Escenario | Clientes | Solicitudes | Fallidas | Códigos | sol/s | mín | media | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) | Inferencias | Descargas | Aciertos caché (mem / solap. / disco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grid (gzip) | 1 | 2036 | 0 | 200: 2036 | 203,4 | 0,9 | 4,9 | 5,2 | 7,8 | 9,0 | 44,6 | 70,8 | 93,8 | 5212 | 0 | 0 | 1639 / 1205 / 0 |
| grid (gzip) | 10 | 2007 | 0 | 200: 2007 | 195,6 | 4,1 | 49,8 | 53,8 | 79,0 | 89,6 | 101,2 | 79,4 | 125,5 | 5118 | 0 | 0 | 1584 / 1168 / 0 |
| grid (gzip) | 25 | 2018 | 0 | 200: 2018 | 196,6 | 12,6 | 124,4 | 125,0 | 169,4 | 188,7 | 223,5 | 85,3 | 125,2 | 5125 | 0 | 0 | 1589 / 1146 / 0 |
| grid (gzip) | 50 | 2203 | 0 | 200: 2203 | 214,7 | 9,3 | 228,9 | 229,0 | 282,8 | 301,0 | 330,7 | 85,3 | 127,2 | 5200 | 0 | 0 | 1763 / 1291 / 0 |
| grid (gzip) | 100 | 2376 | 0 | 200: 2376 | 226,1 | 14,7 | 428,7 | 434,5 | 492,5 | 515,1 | 533,1 | 86,3 | 126,9 | 5191 | 0 | 0 | 1901 / 1412 / 0 |
| mixto (gzip) | 1 | 1289 | 0 | 200: 1289 | 128,8 | 0,9 | 7,7 | 6,6 | 16,0 | 21,2 | 38,4 | 88,3 | 96,0 | 4179 | 0 | 0 | 907 / 189 / 0 |
| mixto (gzip) | 10 | 889 | 0 | 200: 889 | 86,6 | 3,3 | 113,0 | 87,6 | 287,5 | 381,6 | 460,2 | 96,0 | 113,2 | 4281 | 0 | 0 | 636 / 130 / 0 |
| mixto (gzip) | 25 | 937 | 0 | 200: 937 | 91,3 | 52,2 | 269,6 | 237,7 | 520,7 | 648,9 | 744,6 | 104,0 | 114,2 | 4179 | 0 | 0 | 677 / 116 / 0 |
| mixto (gzip) | 50 | 1049 | 0 | 200: 1049 | 99,8 | 12,8 | 491,2 | 471,7 | 738,9 | 906,1 | 1 010,7 | 105,6 | 114,7 | 4059 | 0 | 0 | 730 / 133 / 0 |
| mixto (gzip) | 100 | 1044 | 0 | 200: 1044 | 94,8 | 44,2 | 1 000,4 | 1 007,0 | 1 259,9 | 1 396,5 | 1 471,3 | 118,4 | 114,0 | 4141 | 0 | 0 | 726 / 148 / 0 |
| grandes (gzip) | 1 | 39 | 0 | 200: 39 | 3,8 | 94,3 | 257,7 | 116,5 | 495,3 | 508,6 | 508,6 | 128,8 | 96,7 | 196179 | 0 | 0 | 39 / 0 / 0 |
| grandes (gzip) | 10 | 40 | 0 | 200: 40 | 2,5 | 175,4 | 3 666,3 | 483,0 | 8 507,2 | 8 785,9 | 8 785,9 | 212,7 | 120,6 | 195080 | 0 | 0 | 40 / 0 / 0 |
| grandes (gzip) | 25 | 60 | 0 | 200: 60 | 2,6 | 236,0 | 9 237,3 | 1 517,3 | 22 126,0 | 22 224,1 | 22 224,1 | 350,1 | 120,7 | 197677 | 0 | 0 | 60 / 0 / 0 |
| grandes (gzip) | 50 | 114 | 0 | 200: 114 | 2,6 | 852,2 | 17 589,7 | 3 033,6 | 42 675,6 | 42 977,0 | 43 109,8 | 585,1 | 125,4 | 198702 | 0 | 0 | 114 / 0 / 0 |
| grandes (gzip) | 100 | 140 | 0 | 200: 140 | 2,5 | 609,5 | 37 464,5 | 50 005,7 | 54 843,9 | 55 085,8 | 55 132,2 | 732,8 | 125,0 | 197306 | 0 | 0 | 140 / 0 / 0 |

Precalentamiento: {"primera": 200, "segundos": 0.17}

RSS tras precalentar (MB): 69.7

RSS pico del servidor (MB): 732.6

### `carga_B_gzip1`
| Escenario | Clientes | Solicitudes | Fallidas | Códigos | sol/s | mín | media | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) | Inferencias | Descargas | Aciertos caché (mem / solap. / disco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grandes (gzip) | 1 | 39 | 0 | 200: 39 | 3,8 | 86,2 | 256,7 | 114,0 | 509,3 | 548,9 | 548,9 | 78,7 | 95,3 | 268676 | 0 | 0 | 39 / 0 / 0 |
| grandes (gzip) | 10 | 37 | 0 | 200: 37 | 2,3 | 182,6 | 3 749,4 | 667,9 | 9 027,4 | 9 078,7 | 9 078,7 | 181,3 | 117,2 | 266047 | 0 | 0 | 37 / 0 / 0 |
| grandes (gzip) | 25 | 60 | 0 | 200: 60 | 2,6 | 165,2 | 9 511,5 | 1 381,1 | 22 808,0 | 22 848,6 | 22 848,6 | 336,0 | 119,8 | 270823 | 0 | 0 | 60 / 0 / 0 |

Precalentamiento: {"primera": 200, "segundos": 0.17}

RSS tras precalentar (MB): 69.8

RSS pico del servidor (MB): 335.7

### `carga_C_ventanas8`
| Escenario | Clientes | Solicitudes | Fallidas | Códigos | sol/s | mín | media | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) | Inferencias | Descargas | Aciertos caché (mem / solap. / disco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ventanas | 1 | 1489 | 0 | 200: 1489 | 148,8 | 4,6 | 6,7 | 6,3 | 9,6 | 12,0 | 22,1 | 165,1 | 97,7 | 11896 | 0 | 0 | 1489 / 0 / 0 |
| ventanas | 10 | 1152 | 0 | 200: 1152 | 112,3 | 23,1 | 86,9 | 79,9 | 151,9 | 184,0 | 221,0 | 209,7 | 111,7 | 12162 | 0 | 0 | 1152 / 0 / 0 |
| ventanas | 25 | 1151 | 0 | 200: 1151 | 112,2 | 52,7 | 219,4 | 211,6 | 333,1 | 388,1 | 477,5 | 233,6 | 113,6 | 12026 | 0 | 0 | 1151 / 0 / 0 |
| ventanas | 50 | 1198 | 0 | 200: 1198 | 114,0 | 43,0 | 425,5 | 423,3 | 544,5 | 588,3 | 674,8 | 237,6 | 112,8 | 11863 | 0 | 0 | 1198 / 0 / 0 |
| ventanas | 100 | 1177 | 0 | 200: 1177 | 106,9 | 99,0 | 885,4 | 903,5 | 1 061,1 | 1 110,7 | 1 192,3 | 280,1 | 112,7 | 11941 | 0 | 0 | 1177 / 0 / 0 |

Precalentamiento: {"primera": 200, "segundos": 0.15}

Precalentamiento de ventanas: [{"inicio": "2024-07-05T12:00:00+00:00", "http": 200, "segundos": 0.1}, {"inicio": "2024-07-09T12:00:00+00:00", "http": 200, "segundos": 0.09}, {"inicio": "2024-07-13T12:00:00+00:00", "http": 200, "segundos": 0.09}, {"inicio": "2024-07-17T12:00:00+00:00", "http": 200, "segundos": 0.09}, {"inicio": "2024-07-21T12:00:00+00:00", "http": 200, "segundos": 0.09}, {"inicio": "2024-07-25T12:00:00+00:00", "http": 200, "segundos": 0.09}]

RSS tras precalentar (MB): 157.1

RSS pico del servidor (MB): 279.9

### `carga_D_frio`
| Escenario | Clientes | Solicitudes | Fallidas | Códigos | sol/s | mín | media | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) | Inferencias | Descargas | Aciertos caché (mem / solap. / disco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frio_mismo_bloque | 1 | 1 | 0 | 200: 1 | 0,1 | 8 689,0 | 8 689,0 | 8 689,0 | 8 689,0 | 8 689,0 | 8 689,0 | 489,2 | 247,3 | 17448 | 1 | 1 | 0 / 0 / 0 |
| frio_mismo_bloque | 10 | 10 | 0 | 200: 10 | 1,1 | 2 052,3 | 7 985,3 | 9 466,3 | 9 480,6 | 9 480,6 | 9 480,6 | 475,7 | 259,7 | 22897 | 1 | 1 | 0 / 0 / 0 |
| frio_mismo_bloque | 25 | 25 | 0 | 200: 25 | 2,3 | 2 052,0 | 9 659,4 | 10 693,4 | 10 725,7 | 10 727,5 | 10 727,5 | 498,2 | 263,7 | 24205 | 1 | 1 | 0 / 0 / 0 |
| frio_mismo_bloque | 50 | 50 | 0 | 200: 50 | 5,1 | 2 044,8 | 8 784,2 | 9 520,6 | 9 588,4 | 9 590,9 | 9 590,9 | 509,4 | 256,9 | 23849 | 1 | 1 | 0 / 0 / 0 |
| frio_mismo_bloque | 100 | 100 | 0 | 200: 100 | 10,8 | 2 074,6 | 8 412,2 | 8 946,8 | 9 072,1 | 9 083,2 | 9 083,2 | 542,1 | 249,6 | 23858 | 1 | 1 | 0 / 0 / 0 |

### `carga_E_vivo`
| Escenario | Clientes | Solicitudes | Fallidas | Códigos | sol/s | mín | media | p50 | p95 | p99 | máx (ms) | RSS máx (MB) | CPU serv. (%) | Bytes/resp. (red) | Inferencias | Descargas | Aciertos caché (mem / solap. / disco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixto (gzip) | 1 | 1564 | 0 | 200: 1564 | 156,3 | 1,2 | 6,4 | 4,5 | 16,8 | 25,5 | 31,2 | 66,1 | 98,1 | 4028 | 0 | 0 | 1061 / 0 / 0 |
| mixto (gzip) | 10 | 1293 | 0 | 200: 1293 | 126,0 | 5,0 | 77,6 | 58,9 | 213,7 | 274,4 | 383,1 | 84,9 | 114,0 | 4160 | 0 | 0 | 904 / 0 / 0 |
| mixto (gzip) | 25 | 1114 | 0 | 200: 1114 | 108,6 | 38,2 | 226,8 | 196,5 | 451,7 | 590,7 | 704,8 | 96,9 | 116,2 | 4232 | 0 | 0 | 793 / 0 / 0 |
| mixto (gzip) | 50 | 1270 | 0 | 200: 1270 | 120,8 | 24,0 | 400,4 | 385,5 | 582,3 | 678,1 | 817,7 | 100,1 | 113,4 | 4138 | 0 | 0 | 881 / 0 / 0 |
| mixto (gzip) | 100 | 1337 | 0 | 200: 1337 | 118,7 | 14,9 | 788,4 | 788,8 | 1 047,5 | 1 145,5 | 1 291,1 | 101,6 | 113,9 | 4183 | 0 | 0 | 931 / 0 / 0 |

Precalentamiento: {"primera": 200, "segundos": 0.12}

RSS tras precalentar (MB): 57.2

RSS pico del servidor (MB): 101.6
