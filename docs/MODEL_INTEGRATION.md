# Integración de modelos meteorológicos intercambiables (fases 6B y 6C)

Esta es la infraestructura para cambiar el modelo del producto (Senda, SAR, QuemaSegura y `/api/meteo/*`) **sin tocar los endpoints**.

- El **R13 compacto** sigue siendo el modelo provisional.
- Esta fase **no** elige el modelo final del equipo ni integra pesos de otras ramas.

Cada pieza lleva una de cuatro marcas:

| Marca | Significado |
|---|---|
| ✅ **R13** | Implementado y probado con el R13 compacto real (pesos, datos oficiales, paridad bit a bit) |
| 🧪 **sintético** | Implementado y verificado con pruebas sintéticas (`app/tests/weather/test_modelos.py`) |
| 🔌 **interfaz** | Interfaz preparada; sin código ejecutable verificado con pesos reales |
| ⏳ **pendiente** | Requiere artefactos reales del equipo para validarse |

### Resumen de estado

| Categoría | Elementos |
|---|---|
| **Adaptadores probados con pesos reales** | `corrida12` (los 7 miembros del R13 compacto; paridad bit a bit con la fase 5) |
| **Estrategias verificadas con pruebas reales** | `media_familias` (R13 compacto, miembros reales) |
| **Estrategias verificadas solo con pruebas sintéticas** | `media_miembros`, `ponderada`, `por_variable`, `adaptativa_hora_altura` (igual bit a bit a `adaptativo_r4.combine`), `adaptativa_regimen_hora_altura` (igual bit a bit a `adaptativo_r14.combine`) |
| **Interfaces disponibles sin validar con pesos reales** | Adaptadores `corrida14`, `corrida_torch`, `cpu_r14`, `cpu_r6` y `cpu_r7` |
| **Recetas de ensamble pendientes** | R16 (`adaptativo_r16.py`: `blend`, `recipe_weights`, máscaras), FUSION02/03/04 (blends de CSV sin receta), el plan R13 de 36 miembros con sus checkpoints reales |
| **Requisitos para el modelo definitivo** | Sección 10 (requisitos) y sección 11 (pasos) |
| **Ensayo de sustitución (6C)** | Sección 13: activación, validación y reversión de punta a punta con un candidato **temporal** (no es un modelo de producción) |

El **R13 compacto** sigue siendo el modelo **provisional** (`estado: provisional`).

## 1. Arquitectura

```
endpoints (api.py, senderismo.py, quema_segura.py)          ← no conocen la arquitectura
        │  srv.modelo.predecir(X, t) / .version / .info()
ServicioMeteo (forecast.py)  ← caché por model_version, single-flight, 503 model_unavailable
        │
ModeloMeteo (contrato, inference.py)
        └── EnsambleFamilias / EnsambleModelo  ← construido desde el manifiesto
              ├── adaptadores.py   : un adaptador por miembro → .predecir(X, t) (n,70,35,4)
              └── combinacion.py   : estrategia → (media, desv)
models/registry.json + manifiestos  ← manifiesto.py (esquema, validación estática, huella)
weather.validar_modelo (CLI)        ← validación previa (estática + prueba de inferencia)
weather.activar (CLI)               ← activar / revertir (con reinicio)
```

| Archivo | Rol |
|---|---|
| `app/weather/inference.py` | Contrato `ModeloMeteo`, `Prediccion`, `EnsambleFamilias` (alias `EnsambleModelo`), `desde_registro`, errores `ModeloNoDisponible`, `ModeloNoRegistrado` y `ActivacionRechazada`, validación de entrada/salida |
| `app/weather/adaptadores.py` | Adaptadores de carga |
| `app/weather/combinacion.py` | Estrategias de combinación |
| `app/weather/manifiesto.py` | Esquema, resolución de miembros, validación estática y huella de inferencia |
| `app/weather/validar_modelo.py` | Herramienta de validación previa a la activación |
| `app/weather/activar.py` | Activación y recuperación |
| `models/registry.json` | Registro; R13 compacto con manifiesto v2 completo |
| `models/templates/modelo_final.manifest.template.json` | **Plantilla** para el modelo final (no registrada, no activable) |

## 2. Contrato de inferencia ✅ R13

Todo modelo implementa `ModeloMeteo`:

| Miembro | Contrato |
|---|---|
| `id` | Id del registro |
| `version` | Identidad de inferencia (`<id>-<huella[:12]>`); se calcula **sin cargar torch** |
| `cargar()` | Carga única y perezosa (lock de doble comprobación). Antes valida existencia, sha256, dependencias y contrato. Errores → `ModeloNoDisponible` |
| `predecir(X, t)` | `X (n,17,13,4)`: RH %, T K, U y V m/s, GFS fila 0 = norte. `t`: 'YYYYMMDDHH' UTC estrictamente creciente. Devuelve `Prediccion(media, desv, segundos)` con `(n,70,35,4)`, mismo orden de variables y unidades, WRF fila 0 = sur, columna 0 = oeste. Valida la entrada (forma, horas, finitos, rangos físicos) y la salida (forma, finitos). Una inferencia a la vez |
| `info()` | Metadatos: nombre, estado, versión, `version_pesos`, familias, adaptadores, combinación, métricas verificadas, validación, Kaggle, referencia histórica y `respaldo_de` |
| `validar()` | Informe de validación estática (sin cargar pesos) |
| `faltantes()` | Miembros a los que les falta algún artefacto |

El modelo está separado de los endpoints. El servicio solo usa `version`, `predecir` e `info`, y `/api/meteo/status` usa también `faltantes()`.

## 3. Registro y manifiestos

`models/registry.json`:

```json
{"version_esquema": 2, "activo": "r13", "anterior": null,
 "modelos": {"r13": { ...manifiesto en línea... },
             "otro": {"manifiesto": "models/otro/manifest.json"}}}
```

Una entrada puede contener el manifiesto en línea o referenciarlo con `"manifiesto"`. Las entradas antiguas, con solo `clase`, `carpeta`, `cargador` y `familias`, siguen funcionando: la validación emite el aviso `esquema_antiguo`.

### Esquema del manifiesto (v2)

| Campo | Obligatorio | ¿Entra en la huella? | Contenido |
|---|---|---|---|
| `version_manifiesto` | sí (2) | — | Versión del esquema |
| `nombre`, `descripcion` | sí | no | Nombre legible («R13 compacto») y descripción |
| `estado` | sí | no | `provisional`, `candidato`, `definitivo`, `retirado` o `plantilla` |
| `clase` | no | — | `ensamble_familias` (por defecto) o `ensamble` |
| `arquitectura.adaptador` | sí | **sí** | Adaptador por defecto de los miembros |
| `arquitectura.cargador` | según adaptador | **sí** | `modulo.Clase` o `modulo.funcion` |
| `arquitectura.codigo` | según adaptador | **sí** (sha256 de cada archivo) | Archivos `.py` de inferencia |
| `arquitectura.dependencias` | no | no | Módulos de Python adicionales (se comprueban con `find_spec`) |
| `arquitectura.configuracion` / `normalizacion` | no | no (los archivos sí) | Descripción de `args.json` y `stats.npz` |
| `carpeta` | sí* | — | Base de las carpetas de los miembros (`<carpeta>/<miembro>`) |
| `familias` | sí* | sí (con `media_familias`) | `{familia: [miembros]}`; cada miembro exactamente una vez |
| `miembros.<m>.artefactos.<archivo>.sha256` / `bytes` | **sí** | **sí** (sha256 reales) | Hash de cada peso, estadística y configuración |
| `miembros.<m>.adaptador` / `cargador` / `carpeta` | no | sí | Sobrescriben los valores por defecto (miembros CPU, especialistas) |
| `miembros.<m>.variables_usadas`, `semilla`, `parametros`, `familia` | no | no | Documentación; los especialistas se expresan con peso 0 en la combinación |
| `miembros.<m>.permitir_pickle` | solo `cpu_r7` | no | `true` = autorización humana para deserializar joblib/pickle de procedencia confiable (sección 8b) |
| `combinacion` | sí | **sí** | Estrategia y sus pesos (sección 5) |
| `entrada` / `salida` | sí | sí (contrato fijo) | `forma`, `variables`, `unidades`, `orientacion`, `tiempo`; deben coincidir con el contrato del servicio |
| `contexto_temporal` | sí | sí (el del servicio) | `pasado_h`, `futuro_h` e `init_h`, que no pueden superar 15, 15 y 12 h |
| `datos_estaticos.sha256` | sí | **sí** | sha256 de `data/static.npz` |
| `metricas_verificadas` | sí (`null` si no hay) | no | Solo métricas de **este** modelo (mismos pesos y combinación), con protocolo y fuente |
| `kaggle` | sí | no | `submission`, `score_publico`, `score_privado`, `fecha` |
| `validacion.estado` | sí | no | Por ejemplo `pendiente`, `sin_validacion_supervisada` o `validado_cv`; enlaza los informes |
| `origen` | sí | no | Rama, commit de entrenamiento, obtención de pesos, `verificado` |
| `referencia_historica` | no | no | Métricas de **otros** modelos, siempre con `advertencia` |
| `activacion.permitida` | sí | no | Decisión humana. **Solo `true` autoriza** (desde 6C): `false`, ausente o `activacion` vacío bloquean la activación |
| `activacion.model_version_validada` | **sí** para activar | no | `model_version` exacta que pasó la validación operativa; debe coincidir con la identidad actual (sección 13.6) |
| `activacion.informe_operativo` | **sí** para activar | no | `{archivo, sha256}` del informe de `validar_modelo --inferencia` que revisó quien autoriza; en producción, `models/validaciones/<model_version>.json` |
| `plantilla` | — | — | `true` = no activable |

\* Uno de los dos: `familias` (con `carpeta`) o `miembros` (con `carpeta` en el modelo o en cada miembro).

### Estructura de artefactos

```
models/<id>/
  manifest.json                    (opcional si va en línea en el registro)
  <miembro>/model.pt               (state_dict de PyTorch; torch.load con weights_only por defecto en torch ≥ 2.6)
  <miembro>/stats.npz              (mu_x, sd_x, mu_y, sd_y, base, scale, static; sin pickle)
  <miembro>/args.json              (configuración de entrenamiento: arquitectura y opciones)
  <miembro_cpu>/kernel_state.npz | eof_state.joblib | stats.npz
```

Los pesos del R13 compacto **no se movieron** (`models/senderismo/`). Si el total supera los 100 MB del límite de GitHub, los pesos van fuera del repositorio con sus sha256 en el manifiesto (`models/README.md`).

## 4. Adaptadores (`adaptadores.py`)

| Adaptador | Contrato que delega | Artefactos | Estado |
|---|---|---|---|
| `corrida12` | `modelo_r12.Corrida12(carpeta, st, dev).predecir(X, t)` | model.pt, stats.npz, args.json | ✅ **R13** (los 7 miembros) |
| `corrida14` | `modelo_r14.Corrida14`, mismo contrato (ramas R14–R17, P17B, DATA*) | ídem | 🔌 interfaz; `modelo_r14.py` no está en esta rama → la validación lo rechaza por dependencia |
| `corrida_torch` | Cualquier clase con el contrato de `Corrida8`, declarada en `cargador` y `codigo` | ídem | 🔌 interfaz (el camino de código es el de `corrida12`) ⏳ |
| `cpu_r14` | `modelo_r14_cpu.CorridaCPU14(carpeta, st).predecir` | args.json, stats.npz | 🔌 interfaz ⏳ |
| `cpu_r6` | `modelo_r6_cpu.predict(X, t, st, estado, cfg)` | args.json, kernel_state.npz | 🔌 interfaz (scipy y sklearn no instalados) ⏳ |
| `cpu_r7` | `modelo_r7_cpu.predict(...)` | args.json, eof_state.joblib | 🔌 interfaz; **pickle**: exige sha256 declarado y verificado **y** `permitir_pickle: true` (sección 8b) ⏳ |

Cada adaptador declara artefactos, dependencias, código (para la huella), claves de `stats.npz` esperadas y `VERSION`.

- **Ningún adaptador implementa inferencia propia:** solo llama al código de entrenamiento del equipo.
- **Compatibilidad:** sin `adaptador`, se deduce de `cargador` (`modelo_r12.Corrida12` → `corrida12`, …; una clase desconocida → `corrida_torch`).
- **Especialistas por variable:** un miembro que solo aporta U/V lleva peso 0 en RH/T dentro de `por_variable` o de las adaptativas. Además, no cuenta en la `desv` de esas variables.
- **Adaptadores sintéticos:** solo existen en las pruebas (se registran en `setUp` y se retiran en `tearDown`).

## 5. Estrategias de combinación (`combinacion.py`)

Están desacopladas del cargador: reciben predicciones ya calculadas. Los pesos (última dimensión K) siguen el orden de `miembros`, o de las familias aplanadas si no hay `miembros`.

| Estrategia | Especificación | `desv` | Estado |
|---|---|---|---|
| `media_familias` | `familias` | std entre familias | ✅ **R13** (expresión original, bit a bit) |
| `media_miembros` | — | std entre miembros | 🧪 |
| `ponderada` | `weights (K)`, ≥ 0, Σ = 1 | std entre miembros con w > 0 | 🧪 |
| `por_variable` | `weights (4,K)` (cada fila Σ = 1), `bias (4)` opcional, `recortar_rh` | std por variable entre miembros usados | 🧪 |
| `adaptativa_hora_altura` | `weights (8,3,4,K)`, `bias (8,3,4)`, `elevation_edges` [1000, 3000] | ídem (miembros con algún peso > 0) | 🧪 igual bit a bit a una copia literal de `train/adaptativo_r4.py::combine` (planes R4–R13) ⏳ |
| `adaptativa_regimen_hora_altura` | `weights (4,8,3,4,K)`, `bias (4,8,3,4)`, `threshold` | ídem | 🧪 igual bit a bit a la copia literal de `train/adaptativo_r14.py::{regimes, combine}` (planes R14+) ⏳ |

- **Grupos de las estrategias adaptativas:** hora = hora UTC // 3. Banda de altura = `digitize(dem, [1000, 3000])`. Régimen = 2·(|uv| > threshold) + (U < 0), con el viento medio GFS en `X[:, 6:11, 4:9]`. En ambas se recorta RH a 0–100, como en las recetas.
- **No implementado** (falta una receta rigurosa en el repositorio): las recetas de R16 (`adaptativo_r16.py`: `blend` con `alpha` y máscaras), FUSION02/03/04 (blends de CSV) y cualquier plan «aproximado». Si el modelo final usa una, se añade una estrategia nueva que reproduzca **literalmente** el código exportado por el equipo, con una prueba bit a bit frente a ese código.
- **`desv`** es un indicador de desacuerdo, no una incertidumbre calibrada.

## 6. Validación previa a la activación ✅ R13 · 🧪

```bash
cd app && python -m weather.validar_modelo r13
```

```bash
cd app && python -m weather.validar_modelo r13 --inferencia --salida /tmp/informe.json
```

```bash
cd app && python -m weather.validar_modelo --manifiesto ../models/<id>/manifest.json --id <id> --inferencia
```

El primer comando hace la validación estática (no importa torch ni carga pesos). El segundo añade la prueba con el GFS oficial. El tercero valida un manifiesto aún no registrado.

**Modo estático:**

- es plantilla;
- esquema;
- miembros y familias coherentes;
- artefactos presentes;
- **sha256**;
- adaptador conocido y su estado;
- código de inferencia presente;
- dependencias;
- contrato de entrada/salida (forma, orden de variables, unidades, orientación, tiempo UTC);
- `stats.npz` con las claves de normalización;
- `args.json` legible;
- contexto temporal ≤ el del servicio;
- `static.npz` y su hash;
- plan de combinación válido (formas, simplex, sesgo, umbral);
- disponibilidad de miembros;
- pickle sin hash o sin `permitir_pickle`;
- rutas fuera de `models/` (carpetas, enlaces simbólicos, manifiesto) o código fuera del repositorio;
- cargador no incluido en `codigo` o importado desde otro archivo.

**Modo inferencia:** solo corre si el estático pasa **con todos los sha256 declarados y verificados**. Nunca se ejecutan checkpoints de procedencia desconocida. Registra tiempo de carga, tiempo de inferencia, s/24 h, RSS (máximo del proceso), forma, número de no finitos, rangos por variable frente a rangos físicos (detecta K/°C o fracción/%) y `desv` media. **Usa `data/test.npz` solo como entrada: no tiene etiquetas y no es evidencia de precisión.**

**Resultado real con el R13 compacto** (3 dic 2026, CPU con 4 hilos):

| Campo | Valor |
|---|---|
| Estático | OK, 0 errores, 0 avisos, 21 sha256 verificados |
| Carga | 1,36 s |
| Inferencia | 4,25 s para 87 h (1,17 s/24 h) |
| RSS máximo | 447 MB |
| Salida | (87, 70, 35, 4), 0 no finitos |
| Rangos | RH 11,2–100; T 263,7–298,5 K; U −11,7–9,1; V −16,1–9,2 m/s → unidades compatibles |

La plantilla se rechaza con `plantilla` y sus marcadores `<…>`.

## 7. Activación y recuperación ✅ R13 · 🧪

La selección sigue este orden: `id` explícito > `ANDESGUARD_MODEL` > `activo` del registro.

```bash
cd app && python -m weather.activar --estado
```

```bash
cd app && python -m weather.activar <id>
```

```bash
cd app && python -m weather.activar --revertir
```

- `--estado` muestra el activo, el anterior y si cada modelo es activable (con motivos).
- `<id>` valida, escribe `activo = <id>` y `anterior = <previo>` de forma atómica, y pide reiniciar el servicio.
- `--revertir` vuelve al anterior, que también se valida.

Para probar un modelo sin tocar el registro: `ANDESGUARD_MODEL=<id>` y reiniciar. La variable **no salta** ninguna regla: el modelo tiene que estar autorizado y con evidencia operativa igual que con `activar`, y el respaldo explícito (`ANDESGUARD_MODEL_FALLBACK`) también.

**Rechazos**, que aplican tanto al activar como al arrancar el servicio:

- no registrado (`ModeloNoRegistrado`);
- plantilla;
- sin autorización explícita: `activacion.permitida` distinto de `true`, **incluido el campo ausente** (fase 6C);
- sin evidencia operativa vinculada: falta `activacion.model_version_validada` o `activacion.informe_operativo`, el informe no existe, su sha256 no coincide, no acredita una inferencia exitosa (`tipo`, `ok`, `validacion_operativa`, `inferencia.ok`) o es de otra `model_version`;
- `activacion.model_version_validada` distinta de la identidad actual (cambiaron pesos, código, estadísticas, combinación o preprocesado);
- validación estática fallida (artefactos, hash, dependencias, contrato, plan).

El CLI no modifica el registro si falla. El servicio responde **503 `model_unavailable`** con el motivo, y `/api/meteo/status` muestra `model.error` y `available: false`.

**Sin respaldo silencioso:** si el modelo elegido se rechaza, **no** se vuelve al R13 por defecto. Solo con un respaldo explícito, `ANDESGUARD_MODEL_FALLBACK=<id>`, se usa ese otro modelo, y entonces:

- `/api/meteo/status` incluye `model.fallback = {used: true, requested, reason}` y el aviso `model_fallback`;
- `model.id`/`model_version` son los del respaldo;
- todas las respuestas llevan su `model_version`;
- `/api/pronostico` lleva `modeloId` y `modeloVersion`;
- queda un log de nivel ERROR.

No hay cambio en caliente: activar o revertir requiere reiniciar `app/senderismo.py`.

## 8. Versionado, identidad y caché ✅ R13 · 🧪

`model_version = <id>-<sha256(identidad)[:12]>`. La identidad incluye **solo lo que cambia una predicción**:

- sha256 de los artefactos de cada miembro (pesos, `stats.npz`, `args.json`, …);
- sha256 de `static.npz`;
- adaptador, su `VERSION`, su cargador y el sha256 de cada archivo de código de inferencia (`modelo.py` … `modelo_r12.py` para el R13);
- la estrategia de combinación con sus pesos, sesgos, umbrales y familias (`Estrategia.identidad()`, sin campos de documentación) y su `VERSION`;
- el contrato de entrada/salida, el contexto temporal y `VERSION_PREPROCESADO`.

**No entran:** nombre, descripción, estado, métricas, validación, Kaggle, origen, activación ni referencia histórica. Corregir documentación o métricas **no invalida la caché** (probado). Cambiar pesos, plan o código **sí** la invalida (probado). Regla para quien modifique el código: sube `VERSION` de un adaptador o estrategia, o `VERSION_PREPROCESADO`, solo si cambia el resultado numérico.

Comportamiento de la caché, sin cambios desde la fase 5:

- la clave de bloque incluye `model_version`;
- el mantenimiento borra las predicciones de versiones no activas (`version_modelo`);
- los modelos distintos no comparten bloques (probado: el segundo modelo infiere aunque el primero tenga su bloque en disco, y el mismo modelo reutiliza el disco);
- se conservan los límites (512 MiB / 7 d), las protecciones, el single-flight y una inferencia a la vez.

**R13 compacto:** `model_version` pasó de `r13-2a08b3eb4286`, que solo cubría pesos, estadísticas y configuración, a `r13-796695d7915f`. La antigua se publica como `weights_fingerprint`. Esto invalida **una vez** la caché de predicciones del R13; las predicciones son idénticas bit a bit.

**Endpoints:**

- `GET /api/meteo/status` → `model.{id, name, status, model_version, weights_fingerprint, adapters, combination, verified_metrics, validation_status, kaggle_submission, historical_reference, fallback}` y `declared_metrics` (**obsoleto, siempre `null`**: antes atribuía al modelo activo métricas del R13 de 36 miembros; se conserva por compatibilidad, ver `docs/WEATHER_API.md`);
- `POST /api/meteo/puntos`, `GET /api/meteo/grid` y `POST /api/meteo/sectores` → `meta.model_version`;
- `GET /api/pronostico/{ruta}` → `meta.modeloId` y `meta.modeloVersion` (añadidos).

El frontend no necesita conocer la arquitectura. Senda, SAR y QuemaSegura usan el mismo `servicio()`, y por tanto el mismo modelo activo.

## 8b. Seguridad de los artefactos ✅ R13 · 🧪

- **Rutas autorizadas.** Carpetas de miembros, nombres de miembros y manifiestos externos deben quedar dentro de `<repo>/models/`, también después de resolver enlaces simbólicos. Se rechazan las rutas absolutas y las que contienen `..`, y cada artefacto se resuelve y comprueba. El código de inferencia (`codigo`) solo admite `.py` relativos dentro del repositorio. Los nombres de archivo de los artefactos los fija el adaptador, no el manifiesto.
- **El código ejecutado es el código hasheado.** El módulo del `cargador` debe figurar en `codigo` y debe importarse exactamente desde ese archivo de la raíz; si no, se rechaza (`cargador_no_declarado` o `cargador_otro_origen`).
- **Procedencia.** No se carga ningún artefacto sin sha256 declarado y verificado, ni siquiera en entradas antiguas del registro: allí la falta de hash es solo un aviso de validación, pero `cargar()` lo rechaza. La herramienta de validación tampoco ejecuta la prueba de inferencia en ese caso. No se descargan checkpoints.
- **`torch.load(weights_only=True)`.** `modelo_r8.Corrida8` llama a `torch.load` sin el argumento. Desde torch 2.6 el valor por defecto es `weights_only=True`: solo tensores y tipos permitidos, sin ejecutar código del pickle. No se edita ese módulo base, porque es código del equipo y cambiaría la huella del R13. En su lugar, los adaptadores `corrida*` exigen torch ≥ 2.6 y rechazan `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`. Hay una prueba que verifica que `torch.load` rechaza un pickle con objetos arbitrarios.
- **pickle/joblib.** El **sha256 garantiza integridad (que el archivo no cambió), no seguridad**: un pickle íntegro pero malicioso ejecuta código al cargarse. Por eso `cpu_r7` (`eof_state.joblib`) exige, además del hash, `permitir_pickle: true` en el miembro. Es una decisión humana que solo debe tomarse para artefactos de procedencia confiable (generados por el equipo, con commit conocido) y queda registrada en el manifiesto. Sin ella, la validación falla y el adaptador se niega a deserializar. Los `.npz` se leen siempre con `allow_pickle=False`.

## 9. Pruebas de compatibilidad

```bash
cd app && python -m unittest discover -s tests/weather -p "test_*.py"
```

Son 194 pruebas: las 125 previas más 69 en `test_modelos.py` (9 añadidas en la fase 6C). `test_integracion.py` compara las 7 rutas y QuemaSegura con la referencia de la fase 1 con diferencia 0,0.

| Grupo (`test_modelos.py`) | Cubre |
|---|---|
| `TestRegistroR13` | Nombre «R13 compacto», 7/5, sin métricas propias, cifras históricas solo en `referencia_historica`, sha256 = fase 1, sin plantillas registradas, validación estática OK, `weights_fingerprint`; autorizado con el informe operativo real de 6C para `r13-796695d7915f` |
| `TestEstadoR13` | `/api/meteo/status` con `declared_metrics: null` (obsoleto), `verified_metrics: null` y sin cargar torch |
| `TestManifiestos` | Válido, archivo faltante, hash incorrecto, sin hash (v2 frente a antiguo), contrato (variables, unidades, orientación, forma, tiempo), contexto, `static.npz`, familias, plan, adaptador desconocido, dependencias, manifiesto externo |
| `TestAdaptadores` | Compatibilidad por cargador, `corrida12` como único probado, `corrida14` sin módulo, dependencias CPU, pickle sin hash |
| `TestCombinacion` | Las 6 estrategias; adaptativas bit a bit frente a copias literales de las recetas R4 y R14; formas inválidas; identidad sin documentación |
| `TestModeloYHuella` | Carga única, rechazo si un artefacto cambia, huella invariante a la documentación y sensible a pesos, plan y código |
| `TestSeleccionActivacion` | Registro, id y `ANDESGUARD_MODEL`; no registrado; plantilla, no autorizado y roto rechazados; sin respaldo silencioso; respaldo explícito e identificado; activar, revertir y registro intacto tras un rechazo; sin campo `activacion` no autorizado; sin evidencia operativa, informe inexistente, alterado, estático o fallido, y evidencia de otra versión: rechazados en `activar`, `desde_registro` y `ANDESGUARD_MODEL` con el registro intacto; cambios de pesos, estadísticas, código, combinación o preprocesado anulan la autorización; los metadatos de autorización no cambian `model_version`; el respaldo explícito también debe estar autorizado; validación estática ≠ operativa |
| `TestServicioConModeloIntercambiable` | Caché separada por modelo; identidad en los 4 endpoints; modelo no disponible → 503 |
| `TestCompatibilidadAPI` | Todos los campos de `model` de la fase 5 siguen presentes (R13, sintético y `ModeloMeteo` mínimo) |
| `TestIdentidadCompleta` | La huella cambia con estadísticas, configuración, `static.npz`, `VERSION_PREPROCESADO`, versión de adaptador y de estrategia; no cambia con la documentación del R13 |
| `TestCacheEntreModelos` | Un cambio de `model_version` borra la predicción anterior (`version_modelo`) sin borrar ni volver a descargar el GFS; los bloques en memoria no se comparten entre versiones |
| `TestRespaldoEnEndpoints` | Con respaldo explícito, status, puntos, grid, sectores y el bloque de `/api/pronostico` llevan la identidad del modelo que predijo |
| `TestRegistroAtomico` | Un fallo al escribir (activar o revertir) deja el registro intacto y sin temporales |
| `TestSeguridad` | Carpetas y nombres fuera de `models/`, enlaces simbólicos, manifiesto y código fuera de lugar, cargador no declarado, entradas sin hash no cargables, `torch.load` con `weights_only` y `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` |
| `TestRegresionR13` | `media_familias` frente a la expresión de las fases 1–5 con las predicciones reales de los 7 miembros (bit a bit) |

**Paridad del refactor:** antes de cambiar código se guardó la predicción del R13 (84 h, del 14 al 17 de julio de 2024, `data/test.npz`). Después del refactor, `media` y `desv` son **idénticas bit a bit** (diferencia máxima 0,0; sha256 de `media` `1db7d353…`).

## 10. Requisitos para el modelo final

1. **Mismos pesos que la submission final de Kaggle** (GUIA_EQUIPO §5), con el id de la submission en `kaggle.submission`.
2. Entrenado solo con los datos oficiales y reproducible: commit del código de entrenamiento y notebook.
3. Artefactos completos por miembro con sha256: pesos sin estado del optimizador (`state_dict`, cargable con `weights_only=True`), `stats.npz` sin pickle y `args.json`. Evitar joblib/pickle; si es imprescindible, documentar su procedencia y autorizarlo con `permitir_pickle`.
4. El plan de combinación exportado tal cual lo usó la submission (JSON con `members`, `weights`, `bias`, `threshold`), en un formato que reproduzca una estrategia existente o con su código literal.
5. Contrato de entrada/salida idéntico y contexto temporal ≤ 15/15/12 h (si necesita más, primero hay que ampliar los márgenes de descarga del servicio).
6. Métricas verificadas del **mismo** modelo con protocolo forward (F2 ajuste, F1 selección, F0 diagnóstico) y su fuente.
7. Dependencias adicionales declaradas y añadidas a `requirements-weather.lock.txt` solo si son imprescindibles.
8. Inferencia en CPU razonable: el servicio infiere bloques de unas 130–190 h. Como referencia, el R13 compacto tarda 1,2 s/24 h y ocupa unos 450 MB de RSS.

## 11. Integrar el modelo final paso a paso

1. **Recibir los artefactos** del equipo (ZIP o S3) **fuera del repositorio**, por un canal autorizado y sin credenciales en el código. Verificar los sha256 que publique el equipo.
2. **Copiar** a `models/<id>/<miembro>/...`. Si superan los 100 MB, dejarlos fuera de Git y documentar el enlace en `models/README.md`.
3. **Código de inferencia:** si usa `Corrida14` u otra clase, traer **solo** los archivos necesarios (por ejemplo `modelo_r14.py`) desde el commit de entrenamiento, sin fusionar la rama. Si modifica módulos base que usa el R13 (`modelo.py`, `modelo_r6.py`, `modelo_r8.py`, como en codex/r16-equipo), **no los sobrescribas**: comprueba primero la paridad del R13 con `TestRegresionR13` y `test_integracion` o aísla el código en módulos nuevos.
4. **Manifiesto:** copiar `models/templates/modelo_final.manifest.template.json` a `models/<id>/manifest.json`. Quitar `plantilla` y `_PLANTILLA`, poner `estado: candidato` y rellenar **solo con datos verificados**. Con `sha256sum` se obtienen los hashes de cada artefacto y de `static.npz`.
5. **Plan:** convertir el plan exportado a `combinacion`, con `weights` y `bias` en el orden de `miembros`. Si es una receta nueva, añadir una estrategia que la reproduzca literalmente y una prueba bit a bit frente a su código original.
6. **Registrar** con `"<id>": {"manifiesto": "models/<id>/manifest.json", "activacion": {"permitida": false}}`. Sin el campo, tampoco es activable.
7. **Validar**: `python -m weather.validar_modelo <id>` hasta 0 errores (esto es solo validación **estática**: `validacion_operativa: false`). Después, `--inferencia --salida informe.json`; el informe trae `model_version` y `validacion_operativa: true` solo si la inferencia pasó con esa misma identidad. Revisar tiempos, memoria y rangos.
8. **Comparar** (recomendado): el `test_pred` que generó la submission frente a la salida del servicio con el mismo GFS de `test.npz`. Deben coincidir salvo el redondeo del CSV. Esto **verifica la equivalencia** con la submission; no mide precisión.
9. **Autorizar** (decisión humana, obligatoria): copiar el informe operativo **sin modificarlo** a `models/validaciones/<model_version>.json` y escribir en el registro `activacion = {permitida: true, model_version_validada: <model_version>, informe_operativo: {archivo, sha256}, motivo, fecha}`. `validar_modelo --salida` imprime ese bloque como ayuda (no lo aplica).
10. **Probar sin tocar el registro:** `ANDESGUARD_MODEL=<id>`, reiniciar y revisar `/api/meteo/status` (id, `model_version`, `fallback.used = false`) y las rutas.
11. **Activar:** `python -m weather.activar <id>` y reiniciar. Si hay problemas, `python -m weather.activar --revertir` y reiniciar.
12. **Pruebas:** la suite completa, `test_riesgo` y Node. La paridad de la fase 1 queda ligada al R13: mantenerla para el R13 y añadir un golden propio del modelo nuevo.

**Ejemplo** (hipotético, con nombres ilustrativos: no describe un modelo existente). Un modelo con 2 miembros `corrida14` y 1 especialista de viento CPU, combinados por variable:

```json
"miembros": {
  "full_r14_unet":   {"artefactos": {"model.pt": {"sha256": "…"}, "stats.npz": {"sha256": "…"}, "args.json": {"sha256": "…"}}},
  "full_r14_warp":   {"artefactos": {"…": "…"}},
  "cpu14_viento":    {"adaptador": "cpu_r14", "variables_usadas": ["U", "V"],
                      "artefactos": {"args.json": {"sha256": "…"}, "stats.npz": {"sha256": "…"}}}},
"arquitectura": {"adaptador": "corrida14"},
"combinacion": {"estrategia": "por_variable",
                "weights": [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.4, 0.3, 0.3], [0.4, 0.3, 0.3]],
                "fuente": "train/runs/<plan>.json @ <commit>"}
```

## 12. Limitaciones y pasos que requieren artefactos reales

- Solo `corrida12` y `media_familias` están validados con pesos reales (R13 compacto). Todo lo demás está verificado con pruebas sintéticas o es una interfaz.
- `corrida14`, `cpu_r14`, `cpu_r6` y `cpu_r7` no se han ejecutado con pesos reales. `modelo_r14.py` y `modelo_r14_cpu.py` no están en esta rama, y scipy y sklearn no están instalados.
- Las estrategias adaptativas reproducen las recetas R4 y R14 en pruebas sintéticas. Con un plan real (`r8_final_plan.json` de 36 miembros) no se pueden ejecutar porque faltan sus checkpoints.
- Faltan las recetas de R16 y FUSION.
- No hay cambio en caliente (se reinicia el servicio).
- **Pendiente fuera de alcance:** `app/quema_segura.py:45` (`KAGGLE`), `app/web/index.html:420` y `docs/PROMPT_PRODUCTO_QUEMAS.md` siguen atribuyendo al modelo del producto el LB 0,50752 (ver `docs/MODEL_AUDIT.md`). Corregirlos requiere autorización.

## 13. Ensayo integral de sustitución (fase 6C)

Ensayo de punta a punta de **incorporación, validación, autorización, activación y reversión** sobre HTTP real, con artefactos que ya existían. Fecha: 3 de diciembre de 2026, rama `feature/weather-ai` @ `76e9a44`.

> **El candidato del ensayo NO es un modelo de producción.** `ensayo_media_miembros` reutiliza los **mismos 7 checkpoints del R13 compacto** y solo cambia la combinación a `media_miembros` (media simple de los 7, en vez de la media de 5 familias). No es una arquitectura nueva, no se entrenó, no tiene submission ni métricas, y **no se afirma que sea mejor ni peor**. Existe solo en un registro temporal y sirve para comprobar que el mecanismo de cambio funciona. **Esto no resuelve la integración del modelo final**: los adaptadores `corrida14`, `corrida_torch`, `cpu_*` y las recetas R16/FUSION siguen sin validarse con pesos reales (sección 12).

### 13.1 Aislamiento y reproducción

```bash
/home/user/.venv-weather/bin/python app/tests/weather/ensayo_sustitucion.py --salida informe_ensayo.json
```

`app/tests/weather/ensayo_sustitucion.py` (no es una prueba de `unittest`; tarda unos minutos):

- crea `/tmp/andesguard-ensayo-6c-*` con `registry.json` (copia del de producción + el candidato y los casos de rechazo) y una caché propia;
- arranca `app/senderismo.py` en `127.0.0.1:8761` con `ANDESGUARD_MODEL_REGISTRY` y `ANDESGUARD_CACHE_DIR` apuntando a esa carpeta y `ANDESGUARD_CACHE_GRACE_S=0`;
- usa la CLI real con `--registro` (`weather.validar_modelo`, `weather.activar`, `weather.activar --revertir`);
- **no descarga nada**: modo histórico (`data/test.npz` como entrada), la caché se siembra con una copia del GFS vivo ya existente y el proceso del servidor tiene un proxy muerto (`HTTP(S)_PROXY=http://127.0.0.1:9`), así que cualquier petición a Open-Meteo fallaría en vez de salir;
- no duplica pesos (el manifiesto apunta a `models/senderismo/`), no toca `models/registry.json` y comprueba su sha256 al inicio y al final;
- borra la carpeta temporal al terminar (salvo `--conservar`).

Hardware: contenedor de la sesión, 4 vCPU Intel Xeon 2,10 GHz, 15 GB, solo CPU, torch 2.14.1+cpu.

### 13.2 Flujo ejecutado y resultado (67/67 comprobaciones OK)

| Paso | Acción | Resultado |
|---|---|---|
| A | Servidor con R13 | 5 endpoints HTTP 200; identidad `r13-796695d7915f` en status y en todas las respuestas |
| B | Respuestas de referencia | Guardadas: status, puntos (Huaraz, Lima, uno fuera del dominio), grid IA/GFS, sectores (1 celda y amplio), `/api/pronostico/laguna69` |
| C | Validación de ambos modelos | Estática y `--inferencia` OK (tabla 13.3) |
| — | `activar` sin autorización | Rechazado (exit 1), registro intacto |
| D | Autorización en el registro temporal | `permitida: true`, `model_version_validada: ensayo_media_miembros-e63b8755d855` (la del informe operativo), con el informe enlazado por ruta y sha256 |
| E | `weather.activar ensayo_media_miembros` | `activo = ensayo_media_miembros`, `anterior = r13` |
| F–G | Reinicio y verificación | 5 endpoints 200, identidad `ensayo_media_miembros-e63b8755d855` en todas las respuestas; predicciones IA distintas de A, GFS idéntico |
| H | `weather.activar --revertir` | `activo = r13`, `anterior = ensayo_media_miembros` |
| I–J | Reinicio y verificación | Identidad `r13-796695d7915f`; predicciones y respuestas JSON completas **idénticas** a A (diferencia 0, salvo tiempos y métricas de servicio) |

En cada etapa (A, B, A2) se comprobó: grid IA 70×35 con fila 0 = sur y 3 km; grid GFS nativo 17×13 (independiente del modelo); `grid[celda]` = serie del punto para T, RH y viento; punto fuera del dominio sin valores; unidades declaradas; sector de una celda con mín = media = máx = grid; sector amplio con mín ≤ media ≤ máx y cobertura 100 %; ruta `ia` de forma (72, 15, 4) con los campos `meta` de las fases 1–5; status sin métricas atribuidas. **Ningún endpoint cambió ni necesitó conocer la arquitectura**: solo cambiaron `model.id`, `model_version` y los valores IA.

### 13.3 Validación previa (CLI real)

`data/test.npz` se usa **solo como entrada** (87 h, 2024070200–2024070514): no tiene etiquetas, así que esto **no mide precisión**.

| | R13 compacto | Candidato de ensayo |
|---|---|---|
| `model_version` | `r13-796695d7915f` | `ensayo_media_miembros-e63b8755d855` |
| Validación estática | 0 errores, 0,051 s (`validacion_operativa: false`) | 0 errores, 0,055 s (`validacion_operativa: false`) |
| Carga de los 7 miembros | 1,44 s | 1,46 s |
| Inferencia 87 h | 4,71 s (1,30 s/24 h) | 5,10 s (1,41 s/24 h) |
| RSS máx. del validador | 446,9 MB | 443,7 MB |
| Forma / no finitos | (87, 70, 35, 4) / 0 | (87, 70, 35, 4) / 0 |
| Rangos de salida | RH 11,2–100; T 263,7–298,5 K; U −11,7–9,1; V −16,1–9,2 | RH 11,9–100; T 263,7–298,4 K; U −11,5–9,3; V −16,1–9,2 |
| `validacion_operativa` | `true` | `true` |

Los tiempos son de una sola ejecución en este contenedor y varían entre ejecuciones.

### 13.4 Métricas del servidor (una ejecución)

| | A (R13) | B (candidato) | A2 (R13 tras revertir) |
|---|---|---|---|
| Arranque hasta `status` 200 | 0,39 s | 0,38 s | 0,37 s |
| Primer `status` | 0,007 s | 0,007 s | 0,014 s |
| Primera predicción (carga perezosa + inferencia del bloque) | 11,64 s | 11,03 s | 11,94 s |
| Inferencias del bloque principal | 1 | 1 | 1 |
| RSS máx. del servidor (VmHWM) | 699,4 MB | 782,6 MB | 565,7 MB |
| Concurrencia: 6 solicitudes simultáneas de una ventana nueva | 1 inferencia, 5 esperas | 1 inferencia, 5 esperas | — |

Diferencias (máx. absoluta, mismas consultas):

| | IA grid | RH | T | Viento | Ruta IA | GFS |
|---|---|---|---|---|---|---|
| A vs B | 1,61 | 1,61 % | 0,19 °C | 0,41 m/s | 1,48 | 0,0 |
| A vs A2 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |

La diferencia A vs B solo demuestra que el servicio cambió de modelo de verdad; **no dice cuál es más preciso**.

### 13.5 Caché

| Etapa | Archivos en la caché temporal |
|---|---|
| A | `gfs_vivo_9ebd…` (sembrado) + 2 `pred_*` de r13 |
| B | `gfs_vivo_9ebd…` + 2 `pred_*` del candidato; las de r13 se borraron (`version_modelo`) |
| A2 | `gfs_vivo_9ebd…` + `pred_82f3…` (la de r13 recalculada, mismo nombre que en A); las del candidato se borraron |

- Identidades distintas → claves distintas: B tuvo **0 aciertos de disco** sobre bloques de A e infirió; nunca se sirvió una predicción de otro modelo.
- Solo se invalidan las predicciones de la versión no activa; el GFS **se conserva** y no se volvió a descargar.
- Al revertir, A se **recalcula** (sus bloques se habían borrado) y el resultado es idéntico bit a bit.
- Cada respuesta lleva la identidad del modelo que la calculó.

### 13.6 Evidencia: estática, operativa, autorización y activación (política obligatoria)

Son cuatro cosas distintas, y ninguna implica la siguiente:

1. **Validación estática** (`validar_modelo <id>`): artefactos, sha256, código, dependencias, contrato y plan. **No carga pesos.** El informe dice `tipo: estatica` y `validacion_operativa: false`. Un modelo con solo esta validación **no está validado operativamente** y **no se puede activar**.
2. **Validación operativa** (`validar_modelo <id> --inferencia --salida informe.json`): carga e inferencia reales. El informe incluye `model_version` (identidad exacta), `generado_utc` y `validacion_operativa: true` solo si la inferencia pasó con esa misma identidad.
3. **Autorización humana** en el registro, que enlaza el informe revisado:

   ```json
   "activacion": {
     "permitida": true,
     "model_version_validada": "r13-796695d7915f",
     "informe_operativo": {"archivo": "models/validaciones/r13-796695d7915f.json", "sha256": "a30f8ac6…080f1e"},
     "motivo": "…", "fecha": "2026-12-03"
   }
   ```

4. **Activación** (`weather.activar <id>`) y reinicio.

**Un modelo solo se activa** (CLI `activar`, `--revertir`, arranque del servidor, `ANDESGUARD_MODEL` y respaldo explícito) si se cumplen todas estas condiciones:

- supera la validación estática en ese momento;
- `activacion.permitida` es exactamente `true`;
- `activacion.model_version_validada` coincide **exactamente** con su identidad actual;
- `activacion.informe_operativo` apunta a un informe existente cuyo sha256 coincide y que acredita una validación operativa exitosa de esa misma identidad (`tipo: estatica+inferencia`, `ok`, `validacion_operativa` e `inferencia.ok` en `true`, `model_version` e `inferencia.version` iguales a la autorizada).

**Qué prueba cada cosa:**

- `model_version_validada` **por sí solo no prueba** que se ejecutara una inferencia: es solo la identidad que la persona dice haber validado.
- La evidencia de la ejecución es el **informe enlazado**. El sha256 fija **qué informe exacto** revisó la persona: si el archivo cambia, la autorización deja de valer.
- El hash no es una firma: no prueba que el informe sea auténtico. Un informe falsificado y enlazado con su hash superaría la política. El ensayo lo comprueba a propósito: el modelo `err_carga`, con un informe falso, llega a cargarse y el servidor responde **503 sin cambiar de modelo**.
- Por eso la autorización sigue siendo una **decisión humana** sobre informes generados con el CLI, y los informes de producción se versionan en `models/validaciones/`.

**Sin repetir la inferencia:** en cada arranque solo se leen el informe (unos KB) y los hashes. La inferencia de validación no se repite mientras la identidad autorizada siga siendo la misma.

**Vínculo e invalidación:** `model_version` es la huella de todo lo que cambia una predicción (sección 8). Si cambian los pesos, las estadísticas, la configuración, el código de inferencia, la combinación, `static.npz` o el preprocesado, cambia la identidad. Entonces `model_version_validada` deja de coincidir y el modelo se rechaza con «hay que volver a validar y autorizar».

Cambiar solo documentación, métricas o los propios metadatos de `activacion` (motivo, fecha, informe) **no cambia** `model_version` ni invalida predicciones en caché (probado).

**Rutas:** en producción, `informe_operativo.archivo` es una ruta relativa bajo `models/`. Se rechazan las rutas con `..` y los enlaces simbólicos que salgan de `models/`. Una ruta absoluta solo se acepta para registros temporales (el ensayo): es un JSON de datos y nunca se ejecuta.

**R13 compacto:** autorizado con el informe **real** de su validación operativa de la fase 6C, guardado sin modificar en `models/validaciones/r13-796695d7915f.json`:

- `weather.validar_modelo r13 --inferencia`: 7 miembros cargados en 1,44 s;
- inferencia de 87 h en 4,71 s, forma (87, 70, 35, 4), 0 no finitos, unidades compatibles.

Es una prueba técnica: no mide precisión. Solo cambiaron los metadatos de `activacion` del registro. `model_version` sigue siendo `r13-796695d7915f` y el estado sigue siendo `provisional`.

`weather.activar --estado` muestra por modelo `validacion_operativa_vinculada`, `model_version_validada` e `informe_operativo`.

### 13.7 Rechazos (CLI `activar`: exit 1 y registro temporal byte a byte intacto)

| Caso | Motivo devuelto |
|---|---|
| No registrado | «no está en el registro» |
| Plantilla | «es una plantilla de manifiesto» |
| Checkpoint faltante | «faltan model.pt, stats.npz, args.json» |
| Hash incorrecto | «sha256 distinto del declarado: full_r8_warp_oro/model.pt» |
| Dependencia faltante | «Faltan módulos de Python: …» |
| Plan inválido | «ponderada: los pesos de cada grupo deben sumar 1» |
| `permitida: false` | «sin autorización explícita» |
| **Sin campo `activacion`** | «sin autorización explícita (… si falta, no está autorizado)» |
| Evidencia de otra identidad | «la validación operativa autorizada corresponde a r13-000000000000, pero la identidad actual es …» |
| Sin evidencia operativa (`permitida: true` sin `model_version_validada`)* | «sin evidencia operativa vinculada … la validación estática no basta» |
| Informe enlazado con sha256 distinto* | «no coincide con el sha256 autorizado» |
| **Error de inferencia** (`err_carga`: checkpoints del R13 con `corrida_torch` y `modelo_r9.Corrida9`) | Estática OK; `--inferencia` falla (`RuntimeError` de `load_state_dict`), exit 1, `validacion_operativa: false`. `activar` lo rechaza sin evidencia* y también con su informe fallido enlazado* («no acredita una validación operativa exitosa») |

\* Casos añadidos al fijar la política obligatoria (sección 13.12).

En el servidor:

- `ANDESGUARD_MODEL` = sin campo de activación, no autorizado, hash incorrecto o no registrado → `status.available: false` con el motivo y **503 `model_unavailable`** en los endpoints. **No hay respaldo silencioso**: la variable no salta ninguna restricción.
- `ANDESGUARD_MODEL=rech_sin_evidencia`* → 503, sin respaldo.
- `err_carga` con un informe **falsificado** a propósito (supera la política) → 503 `model_unavailable` al cargar, sin respaldo.
- Respaldo explícito **sin evidencia** (`ANDESGUARD_MODEL_FALLBACK=rech_sin_evidencia`)* → también rechazado, 503.
- Respaldo **explícito** (`ANDESGUARD_MODEL=rech_hash`, `ANDESGUARD_MODEL_FALLBACK=r13`) → status y todas las respuestas identifican a `r13` (el que predice), con `fallback.used: true`, `requested: rech_hash` y el aviso `model_fallback`; valores iguales a A.

### 13.8 Correcciones aplicadas

1. **Autorización explícita.** Antes de 6C, un manifiesto **sin** `activacion` se trataba como `permitida: true`. Ahora solo `permitida: true` autoriza.
2. **Evidencia operativa obligatoria** (decidida tras revisar el ensayo). Antes, `model_version_validada` era opcional, y con `err_carga` se comprobó que un modelo que pasa la validación estática pero no carga **se podía activar** autorizándolo sin evidencia. Ahora la política de la sección 13.6 es obligatoria en `activar`, `--revertir`, `--estado`, `desde_registro`, `ANDESGUARD_MODEL` y el respaldo explícito (`manifiesto.motivos_activacion`).
3. **El R13 compacto** quedó autorizado con su informe real de 6C (solo cambiaron sus metadatos de `activacion`), así que sigue activo con la misma `model_version`.

### 13.9 Compatibilidad

Cualquier registro existente cuyas entradas no tengan `model_version_validada` e `informe_operativo` deja de ser activable hasta que se validen operativamente y se autoricen. Es intencionado: el servicio responde 503 con el motivo y nunca cambia de modelo en silencio. El registro de producción solo contiene el R13, que ya cumple la política.

### 13.10 Limitaciones del ensayo

- El candidato comparte pesos y adaptador (`corrida12`) con el R13: el ensayo valida el **mecanismo** (registro, validación, activación, caché, endpoints, reversión), no la carga de otra arquitectura.
- Solo modo histórico; el modo vivo usó un GFS sembrado sin descargar.
- Métricas de una sola ejecución en este contenedor; no se repitió la campaña de carga de 100 clientes.
- Sin métricas de precisión de ningún modelo.

### 13.11 Lista de comprobación para el modelo final

- [ ] Artefactos reales recibidos por un canal autorizado; sha256 verificados con los que publique el equipo.
- [ ] Mismos pesos y combinación que la submission final (`kaggle.submission`).
- [ ] Código de inferencia traído sin fusionar ramas; paridad del R13 intacta (`TestRegresionR13`, `test_integracion`).
- [ ] Estrategia que reproduce el plan bit a bit frente a su código original (prueba nueva).
- [ ] Registrado con `permitida: false`.
- [ ] `validar_modelo <id>` sin errores (estática).
- [ ] `validar_modelo <id> --inferencia --salida …` con `validacion_operativa: true`; tiempos, memoria y rangos revisados.
- [ ] Equivalencia con el `test_pred` de la submission (no mide precisión).
- [ ] Informe operativo copiado sin modificar a `models/validaciones/<model_version>.json`.
- [ ] Autorización humana con `permitida: true`, `model_version_validada` e `informe_operativo` (ruta y sha256).
- [ ] Ensayo previo en un registro temporal (este flujo: `ensayo_sustitucion.py` adaptado al id nuevo) antes de tocar el registro de producción.
- [ ] `activar`, reinicio, verificación de endpoints e identidad; `--revertir` probado.
- [ ] Suite completa, `test_riesgo` y Node; golden propio del modelo nuevo.
- [ ] Métricas verificadas del mismo modelo en `metricas_verificadas`, con protocolo y fuente.

### 13.12 Reverificación tras fijar la política obligatoria

La herramienta de ensayo se adaptó a la nueva política:

- el r13 del registro temporal hereda la autorización real de producción;
- el candidato se autoriza con el informe que genera el CLI en la carpeta temporal;
- se añadieron los casos sin evidencia, informe alterado, informe fallido, informe falsificado y respaldo sin evidencia.

Se ejecutó **una vez** para comprobar que la herramienta modificada funciona. Esto repitió las inferencias del ensayo (es el propio flujo de punta a punta) y siguió usando solo un registro y una caché temporales, sin descargas.

Resultado: **70/70 comprobaciones OK**:

- mismas identidades (`r13-796695d7915f`, `ensayo_media_miembros-e63b8755d855`);
- A vs A2 con diferencia 0; A vs B con diferencia máxima 1,61 en el grid IA;
- 1 inferencia por etapa y 1 inferencia compartida por 6 solicitudes simultáneas;
- 11 rechazos de `activar` con el registro intacto;
- registro de producción y caché habitual intactos.

Las cifras de latencia y memoria de las secciones 13.3 y 13.4 son las de la ejecución original de la fase 6C (67/67).

**Integrar una arquitectura distinta del R13 sigue requiriendo los artefactos definitivos** del equipo (pesos, `stats.npz`, `args.json`, plan y código) y su validación operativa real. Este ensayo no la sustituye.
