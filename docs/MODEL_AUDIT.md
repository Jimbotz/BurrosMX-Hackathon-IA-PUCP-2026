# Auditoría de modelos candidatos (fase 6A)

Esta es una auditoría de solo lectura, hecha el 3 de diciembre de 2026 desde `feature/weather-ai` con `git fetch`.

- No se entrenó nada ni se descargaron checkpoints.
- No se hicieron submissions.
- Las ramas de entrenamiento se leyeron con `git show` y no se fusionaron.

Las cifras salen de los informes versionados en cada rama. No se recalcularon.

## 1. Modelo desplegado: R13 compacto

| Aspecto | Hecho verificado |
|---|---|
| Miembros | 7 checkpoints **FULL** en `models/senderismo/`, 34 MB, Git normal (sin LFS); añadidos en `86b990d` (30 nov 2026) |
| Familias | 5. U-Net ConvNeXt destilada (3 semillas: `full_r12_moe_unet_distill`, `full_r13_moe_unet_distill_s1`, `_s2`), operador, dilated, pyramid y warp + orografía (`full_r8_warp_oro`) |
| Combinación | Media de cada familia y media simple de las 5 familias; `desv` = std entre familias |
| Carga | `modelo_r12.Corrida12` (cadena `modelo` → `r6` → `r7` → `r8` → `r9` → `r12`) |
| sha256 | Completos en `models/registry.json` y `app/tests/weather/referencia_fase1.json`; coinciden con los de la fase 1 |
| Score Kaggle propio | **Ninguno.** Esta combinación nunca se envió |
| Validación supervisada | **Ninguna verificada.** Los checkpoints FULL se entrenaron con todos los días de entrenamiento, así que evaluarlos en F0/F1/F2 sería en muestra |

### Atribución incorrecta de métricas (corregida en 6B donde el alcance lo permite)

Los números LB **0,50752** y CV F0 **0,4954** pertenecen al **ensamble R13 de 36 miembros**:

- usa pesos adaptativos por hora UTC//3 × banda de altura;
- incluye miembros CPU `n_*`;
- no incluye `full_r8_warp_oro`.

Fuente: `docs/versiones/r13_checkpoint/r8_final_report.csv`, con F1 0,494901 y F0 0,495372. `docs/AUDITORIA_R14.md` lo dice explícitamente: «Constantes Kaggle de R13 no son score de ese ensamble compacto».

| Lugar | Estado tras 6B |
|---|---|
| `models/registry.json` (`metricas_declaradas`) | **Corregido.** `metricas_verificadas: null`, `kaggle.submission: null`, `validacion.estado: sin_validacion_supervisada`; las cifras quedan en `referencia_historica` con advertencia |
| `GET /api/meteo/status` (`model.declared_metrics`) | **Corregido.** El campo se conserva como obsoleto con valor `null` (sin consumidores conocidos); devuelve `verified_metrics: null`, `validation_status` e `historical_reference` rotulada |
| `app/quema_segura.py:45` `KAGGLE = dict(lb_publico=0.50752, modelo_unico=0.49606, cv_f0=0.4954, unet_3_semillas_f0=0.4907)` y `meta.kaggle` en `/api/salidas` | **Pendiente, fuera de alcance.** Requiere autorización. Se muestra en QuemaSegura |
| `app/web/index.html:420` (`m.kaggle`, panel de QuemaSegura) | **Pendiente, fuera de alcance.** El frontend no se modifica |
| `docs/PROMPT_PRODUCTO_QUEMAS.md` (líneas 58, 127, 160) | **Pendiente, fuera de alcance.** Pide presentar «LB 0.50752» como el score del modelo del producto |
| `docs/INVESTIGACION_R8_R9.md`, `docs/PROMPT_SIGUIENTE_RONDA.md` | Correctos: hablan del ensamble de 36 miembros |

**Requisito del reto (GUIA_EQUIPO §5):** «El producto usa el mismo modelo (mismos pesos) que nuestra submission final». El R13 compacto no lo cumple a menos que se envíe tal cual o se reemplace por el modelo final. Por eso el registro lo marca como `provisional`.

## 2. Métrica y protocolo del equipo

- **Métrica:** `score = 1 − mean(RMSE_v / [25.360, 2.0652, 2.6776, 2.0876])` para RH, T, U y V. Mayor es mejor y solo cuentan las horas múltiplo de 3.
- **Leaderboard:** el público usa aproximadamente el 30 % de los días de test. El privado (aproximadamente el 70 %) es el que cuenta.
- **Folds forward con purga de 24 h:**
  - F2 = 16–31 de mayo (temprano 16–22, tardío 24–31);
  - F1 = 1–15 de junio (selección);
  - F0 = 16–30 de junio (diagnóstico; se consultó muchas veces, así que está algo sesgado).

## 3. Candidatos (cifras de los informes de cada rama)

| Candidato | Rama @ commit | LB público | F1 | F0 | F2 tardío | Pesos en el repo |
|---|---|---|---|---|---|---|
| U-Net 3 semillas (checkpoints por fold) | — (`docs/INVESTIGACION_R8_R9.md`) | 0,49606 | — | 0,4907 | — | Solo los FULL desplegados |
| R4 | — (`docs/INVESTIGACION_R8_R9.md`) | 0,50468 | — | — | — | No |
| R6 campeón | — (`docs/INVESTIGACION_R8_R9.md`) | 0,50721 | — | — | — | No |
| R13 (36 miembros) | ml/burrosmx-r16 (`docs/versiones/r13_checkpoint`) | 0,50752 | 0,494901 | 0,495372 | — | No |
| R14 base | ml/burrosmx-r14 @ d793270 | — | 0,494069 | 0,495551 | — | No |
| R15 selección | ml/burrosmx-r15 @ 65af91a | — | 0,495158 | 0,495896 | — | No |
| R16 (129 miembros) | ml/burrosmx-r16 @ f9fd494 | 0,51040 | 0,496347 | 0,496299 | 0,518260 | No |
| FUSION02 | (blend de CSV) | 0,51205 | 0,496900 | 0,497624 | 0,519562 | No; sin receta en el repo |
| R17 | ml/burrosmx-r17 @ 25cd57d | — | — | — | — | No |
| P17B, R19–R33 | codex/r16-equipo @ 84015e9 | — | — | — | — | No (AWS S3 privado) |
| DATA01 / 03 / 05 | ml/burrosmx-data01 @ e941b9a, data03 @ b3aca9b, data05 @ 42d2daf | — | — | — | — | No |

Referencias: main @ c860946. FUSION03 y FUSION04 son también blends de CSV sin receta reproducible.

### Hallazgos de compatibilidad

1. **Ningún candidato tiene pesos accesibles en GitHub.** No hay `.pt` ni LFS, y `models/README.md` conserva «[pegar link]». Los pesos viven en ZIP privados o en AWS S3 (P17B). Integrar cualquiera exige recibir los artefactos y sus sha256.
2. **Corrida14** (`modelo_r14.py`) extiende `Corrida12` con el mismo `predecir(X, t)` y añade canales de viento (`wind_r14`). Es la base de R14–R17, P17B y DATA*, y no está en esta rama.
3. **Planes de mezcla:**
   - R4–R13 usan pesos `(8 horas, 3 bandas, 4 vars, K)` más `bias (8,3,4)` (`train/adaptativo_r4.py::combine`).
   - R14+ añaden 4 regímenes de viento: `(4, 8, 3, 4, K)` más `threshold` (`train/adaptativo_r14.py::combine`).
   - R15/R16 usan planes por variable con especialistas cuyas salidas RH/T no se usan.
   - Las recetas de R16 (`adaptativo_r16.py`: `blend`, `recipe_weights`, máscaras) no se reproducen aquí.
4. **Miembros CPU:**
   - `modelo_r6_cpu` (`kernel_state.npz`) y `modelo_r7_cpu` (`eof_state.joblib`, pickle) necesitan scipy, sklearn, joblib y threadpoolctl.
   - `modelo_r14_cpu.CorridaCPU14` usa `args.json` y `stats.npz`.
   - Ninguno está en `requirements-weather.lock.txt`.
5. **DATA01:** «No hay soporte de inferencia de producto/full para estas nuevas stats».
6. **codex/r16-equipo** modifica módulos base (`modelo.py` con `gfs_history`, `modelo_r6.py` con `_warp_features`, `modelo_r8.py`). Integrarla exigiría comprobar la paridad del R13 antes de tocar esos archivos. La línea GuilleCSS los deja idénticos a los nuestros.
7. **Reglas:** solo datos oficiales para entrenar y para Kaggle; se permiten modelos preentrenados públicos; el producto debe usar los mismos pesos que la submission final.

## 4. Consecuencias para la fase 6B

- La infraestructura debe admitir Corrida12/Corrida14, miembros CPU, especialistas por variable y planes adaptativos, **sin suponer** cuál será el modelo final.
- Toda métrica del registro debe ser del mismo modelo (mismos pesos y combinación), con su fuente.
- Integrar el modelo final requiere sus artefactos reales y sus sha256, el plan exportado, el commit de entrenamiento y el id de la submission (ver `docs/MODEL_INTEGRATION.md`).
