# Investigación R8–R9: dónde está el error del viento y qué probar

> Rama `ml/burrosmx-r8`. Continúa la línea R1–R7 (campeón R6: 0.50721 público, F0 0.493048) con su protocolo forward, la métrica fija oficial en horas Kaggle y sus artefactos. No usa las predicciones del ensamble original de 18 modelos ni datos externos. Nada aquí reemplaza al campeón.

## 1. Revisión de R7 (implementada, sin resultados todavía)

R7 cubre: atención axial, filtros dinámicos de 9 vecinos, recurrencia diagonal con compuertas, subbandas Haar, MoE por variable, operador+MoE, variantes de continuidad de MoE/warp/operador (ancho, `vw` 0.85/0.85/1.15/1.15, rango) y métodos CPU sobre modos EOF (PLS, ExtraTrees, RFF+Ridge, HistGB). **Ninguna familia de R7 agrega información nueva de entrada**: todas cambian cómo se procesan las mismas variables. R8 y R9 apuntan a lo que falta: **representaciones físicas del viento en terreno complejo, el cambio de régimen hacia el test y la estructura temporal del error.**

## 2. Diagnóstico del error del viento (`analysis/diag_viento.py`)

Modelo: `r8_moe_ctrl` (= `r6_moe` reentrenado en la RTX 2060), fold 0, horas Kaggle. Score F0 0.4727 (el `r6_moe` original: 0.4727). F1 0.4653 vs 0.4651 y F2 0.4891 vs 0.4866: **la variación por hardware/semilla es ~0.002**, que hay que descontar antes de atribuir mejoras.

### 2.1 Escala espacial (fracción del MSE)

| | Media del dominio | Gran escala (> ~27 km) | Pequeña escala (< ~27 km) |
|---|---|---|---|
| U | 0.04 | 0.29 | **0.50** |
| V | 0.02 | 0.30 | **0.49** |

La mitad del error está **por debajo de la resolución del GFS**: es estructura forzada por el relieve, más la variabilidad interna del WRF. Ahí actúan las representaciones topográficas, no un GFS "mejor interpolado".

### 2.2 Tiempo (fracción del MSE)

| | Sesgo fijo por (hora, píxel) en el periodo | Persistente dentro del día (misma corrida WRF) |
|---|---|---|
| U | **0.16** | **0.28** |
| V | **0.16** | **0.30** |

- **16 % del error es un patrón fijo por hora y píxel durante las 2 semanas del fold.** La base con sesgo de 14 días no lo captura porque el régimen cambia entre el entrenamiento y la validación. En el test (5 semanas, otra temporada) se espera mayor.
- **~30 % del error persiste a lo largo del día:** cada día es una corrida del WRF y comparte un estado que el modelo no infiere.

### 2.3 Velocidad vs dirección

- **74 % del error vectorial es de velocidad** (MSE a lo largo del viento 3.67) **y 26 % de dirección** (MSE a través 1.29).
- Velocidad predicha −0.52 m/s en promedio; desviación 1.96 contra 2.24 real.

### 2.4 Regímenes del flujo GFS: el test es otro régimen

Flujo medio del GFS en el centro del dominio, horas Kaggle:

| Régimen | % train | **% test** | RMSE U F0 | RMSE V F0 |
|---|---|---|---|---|
| Del NE | 30 % | **45 %** | 1.35 | 1.22 |
| Del E | 28 % | **36 %** | 1.69 | 1.47 |
| Del O | 11 % | 0.8 % | 1.91 | 1.83 |
| Viento fuerte (tercil superior del train) | 33 % | **75 %** | **1.73** | **1.58** |
| Viento débil / medio | 67 % | 25 % | 1.54–1.59 | 1.45–1.48 |

**El test (julio–agosto) es 75 % de flujo fuerte y 82 % del este.** El train tiene 33 % de flujo fuerte. Justo con flujo fuerte el error del viento es mayor. Es la explicación más concreta de por qué el viento pesa tanto en Kaggle.

### 2.5 Por hora y altura

- 00 UTC casi perfecto (U 0.27, V 0.24: reinicio del WRF). Peor a las **21 UTC** (U 1.86, V 1.92: tarde, brisas de valle) y de 06 a 12 UTC.
- Peor entre **2000 y 3000 m** (U 1.92) y V entre 1000 y 3000 m. Mejor en la costa.

### 2.6 Hipótesis descartada con evidencia: recalibrar la magnitud del viento

Factor α por hora ajustado fuera de muestra en F2+F1 y aplicado en F0, tanto alrededor de 0 como alrededor de la media por (hora, píxel). **Empeora F0 (−0.0009 y −0.0011).** El α óptimo en F1/F2 es < 1: la "subestimación" de la velocidad es la contracción óptima para RMSE cuando la dirección es incierta. **No repetir.**

## 3. R8 (en curso)

Ver `LEEME_RONDA8.md`. Agrega lo que una CNN no construye fácilmente: el **producto viento GFS × pendiente** (ascenso orográfico en 3 escalas, componentes a lo largo y a través de la ladera) y **relieve ampliado** (curvatura, profundidad de valle, orientación), sobre MoE, operador y warping, con un especialista en viento. Ataca el error de pequeña escala (2.1) y el de velocidad (2.3).

## 4. Propuestas R9 (priorizadas por evidencia)

### P1 — Exposición/abrigo no local del relieve según el flujo (índice Sx de Winstral)
- **Por qué:** 74 % del error es de velocidad y la mitad es de pequeña escala. La aceleración en crestas y el abrigo a sotavento dependen del relieve **río arriba**, no de la pendiente local que usa R8.
- **Qué es:** para cada celda y la dirección del flujo GFS en t, la pendiente máxima hacia el terreno a barlovento a 6, 15 y 30 km (Sx), más el desnivel a barlovento y sotavento.
- **Antecedentes:** Sx es estándar para viento y redistribución de nieve en montaña ([Winstral y Marks; SMRF](https://smrf.readthedocs.io/en/latest/user_guide/wind_models.html)). Wind-Topo ([Dujardin y Lehning, 2022](https://infoscience.epfl.ch/handle/20.500.14299/186962)) muestra que combinar el estado atmosférico en varias escalas con descriptores topográficos captura la aceleración en crestas, el abrigo y la deflexión.
- **Producto:** solo usa GFS y relieve.
- **Costo:** bajo (canales dinámicos como en R8). Requiere precomputar Sx para un conjunto discreto de direcciones e interpolar.

### P2 — Corrección del cambio de régimen (covariate shift)
- **Por qué:** sección 2.4. El test es 75 % de flujo fuerte del este y el train 33 %.
- **Opciones:**
  - (a) **Validación ponderada por régimen:** reponderar las horas de F0/F1/F2 para que la distribución (dirección × velocidad) se parezca a la del test, y elegir modelos y pesos del ensamble con ese score. Así la selección apunta a lo que se califica.
  - (b) **Ponderación por importancia en el entrenamiento** con la razón de densidades test/train de esos regímenes.
- **Decisión del equipo (29 nov): no usar el test.** Las dos opciones anteriores necesitarían la distribución del GFS del test, así que se reemplazan por una versión **solo con el train**.
- **Justificación sin el test:** el propio train muestra la tendencia hacia la temporada seca. El flujo fuerte del este pasa de 2 % (febrero) a 27 % (marzo), 13 % (abril), 24 % (mayo) y **39 % (junio)**, y el flujo del oeste baja de 59 % a 22 %.
- **Método:** `--regime_r9` (a implementar). Cada hora del train del fold se clasifica por régimen GFS (8 sectores de dirección × 3 terciles de velocidad). Se pondera por `p_últimos30días(régimen) / p_train(régimen)`, con suavizado y recorte [0.3, 3]. La distribución objetivo son los **últimos 30 días del train de cada fold**, así la validación forward sigue siendo honesta.
- **Diferencia con lo que falló:** `recent30x3` (−0.008) sobremuestreaba días recientes. Aquí se aprovechan **todos** los días con ese régimen, también de marzo o abril.
- **Transparencia:** la hipótesis surgió del diagnóstico 2.4, que calculó la distribución de regímenes del GFS del test (solo entradas, sin etiquetas). El método no usa el test.
- **Costo:** bajo: un peso por muestra en la pérdida (ya existe la infraestructura de `focus_r5`).

### P3 — Ensamble con compuertas por régimen (el P1 del informe, ahora cuantificado)
- **Por qué:** el error cambia mucho con el régimen (U 1.35 con NE contra 1.91 con O).
- **Qué es:** pesos de ensamble por (sector de dirección × tercil de velocidad del GFS) además de hora × altura, con contracción hacia los pesos R6 y pocos grupos.
- **Dónde se corre:** requiere los runs R1–R7, así que va **en la máquina del compañero**. Se puede entregar el código como `adaptativo_r9.py`.

### P4 — Latente del día (FiLM): la corrida del WRF como unidad
- **Por qué:** ~30 % del error del viento persiste en el día.
- **Qué es:** un codificador global de los 8 GFS del día (00…21 UTC) más el de las 00 UTC produce un vector que modula (FiLM) el decodificador de todas las horas del día.
- **Diferencia con lo probado:** el Transformer diario de R6 atiende por celda en el tiempo y no produce un estado global del día.
- **Cuidado:** inferencia con el pronóstico del día completo (el producto lo tiene).

### P5 — Supervisión temporal multitarea
- **Qué es:** cabezas auxiliares que predicen el WRF en t−1 y t+1 desde las mismas características. Triplican la supervisión por muestra y fuerzan coherencia temporal, y se descartan en la inferencia.
- **Costo:** muy bajo. **Producto:** sin cambios.

### Descartado o no prioritario
- Recalibrar la magnitud del viento (2.6).
- Pérdidas espectrales o de gradiente (afinan campos pero suben el RMSE).
- NLL heteroscedástica (para RMSE el óptimo es la media condicional).
- Difusión (objetivo probabilístico, ver informe R1–R7).

## 5. Resultados R8 y R9 (RTX 2060, protocolo forward, métrica fija, horas Kaggle)

Todas las corridas están en `docs/versiones/r8r9_checkpoint/corridas.json` (39 = 13 configuraciones × 3 folds: score, RMSE por variable, argumentos).

### 5.1 Modelos individuales

| Configuración | F0 | F1 | F2 | **Media** | RMSE F0 (RH, T, U, V) | Contra la referencia |
|---|---|---|---|---|---|---|
| `r8_moe_ctrl` (= `r6_moe`) | 0.4727 | 0.4653 | 0.4891 | **0.4757** | 8.87, 0.877, 1.633, 1.513 | `r6_moe` original: 0.4748 |
| **`r9_moe_aux`** | 0.4713 | 0.4684 | 0.4893 | **0.4763** | 9.00, 0.865, 1.630, 1.528 | +0.0006 (ruido; F1 +0.003) |
| `r8_moe_oroterr` | 0.4712 | 0.4593 | 0.4908 | 0.4738 | 9.02, 0.870, 1.624, 1.529 | −0.002 |
| `r9_moe_regime_aux` | 0.4661 | 0.4664 | 0.4874 | 0.4733 | 9.12, 0.880, 1.648, 1.533 | −0.002 |
| `r9_moe_regime` | 0.4689 | 0.4631 | 0.4869 | 0.4729 | 8.81, 0.881, 1.640, 1.541 | −0.003 |
| `r8_warp_oro` | 0.4652 | 0.4634 | 0.4896 | 0.4727 | 9.00, 0.889, 1.638, 1.549 | +0.002 contra `r6_warp` |
| `r9_operator_regime` | 0.4680 | 0.4627 | 0.4860 | 0.4722 | 8.78, 0.879, 1.638, 1.553 | ≈ `r6_operator64` (0.4725) |
| `r8_moe_terrain` | 0.4663 | 0.4602 | 0.4881 | 0.4716 | 8.95, 0.891, 1.656, 1.528 | −0.004 |
| `r8_moe_oro` | 0.4686 | 0.4693 | 0.4764 | 0.4714 | 8.85, 0.866, 1.646, 1.550 | −0.004 |
| `r9_moe_sx` | 0.4706 | 0.4602 | 0.4818 | 0.4709 | 9.14, 0.867, 1.620, 1.529 | −0.005 |
| `r9_moe_sx_regime` | 0.4700 | 0.4614 | 0.4799 | 0.4704 | 8.89, 0.876, 1.633, 1.536 | −0.005 |
| `r8_operator_oro` | 0.4683 | 0.4599 | 0.4754 | 0.4679 | 8.79, 0.880, 1.653, 1.538 | −0.005 contra `r6_operator64` |
| `r8_moe_oro_wind` | 0.4648 | 0.4513 | 0.4829 | 0.4663 | 9.28, 0.920, **1.611**, 1.519 | −0.009 (mejor U de todas) |

**Lectura:**
- **Ninguna hipótesis mejora un modelo individual por encima del ruido.** La variación por hardware/semilla es ~0.002.
- La supervisión temporal auxiliar es la única neutra o positiva.
- La orografía explícita, Sx y el relieve ampliado **empeoran solos**, sobre todo en F2, que se entrena con menos datos.
- La ponderación por régimen no mejora los folds. En F0 el viento empeora levemente.

### 5.2 Diversidad para el ensamble (`analysis/mini_ensamble.py`)

Pesos por variable con selección greedy en F2+F1; F0 no se usa para elegir.

| Pool | F0 | F1 | F2 |
|---|---|---|---|
| Control solo | 0.4727 | 0.4653 | 0.4891 |
| R9 + control (7 modelos) | 0.4906 | 0.4879 | 0.5112 |
| Solo R8 (7 modelos) | 0.4928 | 0.4858 | 0.5130 |
| **R8 + R9 (13 modelos)** | **0.4933** | 0.4900 | 0.5149 |
| Referencia: campeón R6 (86 candidatos, otro método de pesos) | 0.4930 | 0.4928 (selección) | — |

- Los modelos con orografía o relieve, **peores solos, son los que más usa el ensamble para U y V** (`r8_warp_oro`, `r8_moe_oroterr`). Las representaciones nuevas generan **errores distintos**: valen como diversidad, no como reemplazo.
- Esto **no** demuestra que mejoren el ensamble R6: la diversidad que aportan puede solaparse con la de sus 86 candidatos.
- **Prueba decisiva:** agregar `r8_*`/`r9_*` al pool en `adaptativo_r7.py` (grupo `R6_plus_R8R9`) en la máquina que tiene los runs R1–R7, con su mismo protocolo (F2 ajuste, F1 selección, F0 diagnóstico).

### 5.3 Campeón R6 reproducido en la RTX 2060 y ensamble adaptativo (`train/adaptativo_r8.py`)

Sin los runs del campeón en esta PC, se reentrenaron sus **12 miembros de mayor peso** con sus configuraciones exactas, más `r8_moe_ctrl` (= `r6_moe`). Son 13 miembros en total, con CV y full.

- **Fidelidad individual:** `n_ridge` sale idéntico. `r6_operator_long`, `r6_dilated` y `r6_warp_s9` quedan a ≤0.0015 de los números originales.
- **Mismo método de pesos que R3–R7** (`adaptativo_r4`):
  - Gram de errores fuera de muestra.
  - Pesos por variable × hora UTC//3 × banda de altura.
  - Ajuste en F2, selección en F1, reajuste en F2+F1. F0 solo como diagnóstico.

| Grupo | Miembros | Modo | **F1 (selección)** | F0 | RH | T | U | V |
|---|---|---|---|---|---|---|---|---|
| *Campeón R6 original (otra máquina)* | *86* | — | *0.4928* | *0.4930* | *8.447* | *0.825* | *1.565* | *1.484* |
| R6aprox (reproducido) | 13 | hour_height | 0.49294 | 0.49243 | 8.459 | 0.829 | 1.565 | 1.485 |
| R6aprox + R8/R9 | 25 | hour_height | 0.49323 | **0.49410** | 8.469 | 0.825 | 1.560 | 1.477 |
| R6aprox + R10 | 18 | hour_height | 0.49348 | 0.49292 | 8.479 | 0.828 | 1.564 | 1.480 |
| **all (elegido por F1)** | 30 | hour_height | **0.49368** | 0.49406 | 8.479 | 0.825 | 1.560 | 1.476 |
| Solo R8/R9/R10 (+ control) | 18 | hour_height λ3 | 0.48824 | 0.49415 | 8.475 | 0.829 | 1.565 | **1.468** |

**Lectura:**
- **La reproducción es fiel.** Con 13 miembros se llega al nivel del campeón de 86, tanto en F1 como en F0.
- **R8/R9 aportan diversidad real sobre el pool R6:** F1 +0.0003 y F0 +0.0017. La mejora está en U (−0.005) y V (−0.008), la prioridad pedida.
- **R10 suma poco en el ensamble** (F1 +0.0003 sobre R8/R9, F0 ≈ igual). Era esperable: el alumno destilado aprende del promedio de esos mismos miembros, así que se parece a ellos.
- **La ganancia total es real pero pequeña:** F1 +0.0007 y F0 +0.0016. Con LB ≈ F0 + 0.014 da ~0.508, contra 0.507. **No basta para reemplazar al campeón.**
- Submission candidata exportada **sin enviar** (`train/runs/submission_r8_final_plan_*.csv` en la PC).

### 5.4 R10: varianza temporal, pérdida multiescala y destilación (`train/ronda10.py`, `train/maestro.py`)

**Maestro:** promedio simple de un pool fijo de 13 modelos de R6–R9 (`train/runs/maestro_pool.txt`).
- Se usan los modelos del mismo fold, así que solo vieron datos anteriores al fold menos 24 h.
- Predice las horas de entrenamiento del alumno. Las demás horas quedan en NaN.
- Objetivo del alumno = α·WRF + (1−α)·maestro, con α = 0.5.
- **No hay fuga:** el fold de validación nunca entra ni al maestro ni al alumno.

| Configuración | F0 | F1 | F2 | **Media** | RMSE F0 (RH, T, U, V) | Contra `r8_moe_ctrl` (0.4757) |
|---|---|---|---|---|---|---|
| **`r10_moe_distill`** | **0.4783** | **0.4708** | **0.4945** | **0.4812** | 8.95, 0.859, **1.612**, **1.495** | **+0.0055, gana en los 3 folds** |
| `r10_moe_aux_ms` | 0.4666 | 0.4589 | 0.4928 | 0.4727 | 9.04, 0.885, 1.639, 1.538 | −0.003 |
| `r10_moe_dstd` (std ±12 h del GFS) | 0.4618 | 0.4625 | 0.4897 | 0.4713 | 9.14, 0.886, 1.665, 1.549 | −0.004 |
| `r10_moe_ms` (pérdida multiescala) | 0.4701 | 0.4599 | 0.4839 | 0.4713 | 8.87, 0.879, 1.635, 1.531 | −0.004 |
| `r10_small_distill` (ancho 32) | 0.4699 | 0.4502 | 0.4885 | 0.4695 | 9.18, 0.887, 1.612, 1.518 | −0.006 (con menos parámetros) |

**Lectura:**
- **La destilación es la primera hipótesis desde R6 que mejora un modelo individual por encima del ruido**: +0.0055 en cada fold, más del doble de la variación por semilla.
- La mejora es **en el viento**: U 1.633 → 1.612 y V 1.513 → 1.495.
- **Hipótesis:** el maestro es un campo suave. Mezclarlo con el WRF quita al objetivo parte del ruido de escala chica (el 50% del error del viento), que el alumno no puede predecir y solo memoriza. Funciona como *label smoothing* espacial.
- **Valor para el producto:** un solo modelo destilado tiene el costo de inferencia de uno y cierra parte de la distancia con el ensamble. En F0, el control da 0.4727, el mejor destilado 0.4807 y el ensamble 0.494. Ver §5.5. El alumno chico (ancho 32) iguala al control en U con menos parámetros.
- **Descartado:**
  - La varianza temporal como entrada (`dstd`) empeora RH y viento. La señal temporal ya entra por los lags ±3 h.
  - La pérdida multiescala no ayuda sola ni junto con la supervisión auxiliar.

### 5.5 R11: ¿la destilación es robusta? (`train/ronda11.py`)

Se usa el mismo maestro por fold. Cada familia se compara contra su versión sin destilar, con la misma configuración.

| Familia | Sin destilar | Destilada (α = 0.5) | Δ media | Folds que mejoran | RMSE F0 U, V destilada |
|---|---|---|---|---|---|
| MoE, semilla 0 (`r10_moe_distill`) | 0.4757 | 0.4812 | +0.0055 | 3/3 | 1.612, 1.495 |
| MoE, semilla 9 (`r11_moe_distill_s9`) | 0.4757 | 0.4764 | +0.0007 | 2/3 | 1.620, 1.494 |
| Operador largo | 0.4693 | 0.4769 | **+0.0076** | 3/3 | 1.643, 1.525 |
| Dilated | 0.4712 | 0.4794 | **+0.0082** | 3/3 | 1.607, 1.509 |
| Warp | 0.4707 | 0.4749 | +0.0042 | 2/3 (F2 empata) | 1.624, 1.526 |
| Pyramid (original del compañero) | 0.4694 | 0.4771 | **+0.0077** | 3/3 | 1.591, 1.499 |

**Dosis** (MoE; objetivo = α·WRF + (1−α)·maestro):

| α | F0 | F1 (selección) | F2 | Media |
|---|---|---|---|---|
| 1.0 (sin maestro, control) | 0.4727 | 0.4653 | 0.4891 | 0.4757 |
| 0.7 | 0.4755 | 0.4672 | 0.4919 | 0.4782 |
| 0.5 (s0 / s9) | 0.4783 / 0.4757 | 0.4708 / 0.4629 | 0.4945 / 0.4906 | 0.4812 / 0.4764 |
| **0.3** | **0.4807** | **0.4712** | **0.4986** | **0.4835** |

**Lectura:**
- **La destilación mejora las 5 familias**, entre +0.004 y +0.008. Mejora 13 de 15 comparaciones por fold; hay un empate y una baja.
- **La curva de dosis es monótona:** más maestro, mejor. Esto apoya la hipótesis de que el maestro le quita ruido al objetivo.
- **La variación por semilla es mayor de lo que suponíamos.** Con α = 0.5, el MoE da 0.4812 o 0.4764 según la semilla (±0.0025). La ganancia de una sola corrida no basta; la evidencia está en el patrón entre familias y dosis.
- **El mejor modelo individual de toda la línea es `r11_moe_distill_a3`: 0.4835** (+0.0078 sobre el control).
**Ensamble adaptativo con R11** (mismo método que §5.3; 37 modelos completos):

| Grupo | Miembros | F1 (selección) | F0 | U | V |
|---|---|---|---|---|---|
| R6aprox | 13 | 0.49294 | 0.49243 | 1.565 | 1.485 |
| R6aprox + R8/R9 | 25 | 0.49323 | 0.49410 | 1.560 | 1.477 |
| R6aprox + R10/R11 | 25 | 0.49315 | 0.49308 | 1.563 | 1.478 |
| **all (elegido)** | 37 | **0.49346** | 0.49404 | 1.560 | 1.476 |
| *all antes de R11 (§5.3)* | *30* | *0.49368* | *0.49406* | *1.560* | *1.476* |
| Solo R8–R11 (+ control) | 25 | 0.48762 | 0.49448 | 1.565 | **1.466** |

- **R11 no mejora el ensamble:** F1 −0.0002 y F0 igual. Los alumnos destilados aprendieron del promedio de esos mismos miembros. Son mejores solos, pero no aportan errores distintos.
- **Más miembros = más pesos que ajustar** (variable × hora × altura sobre F2). Con 37 miembros, el ajuste empieza a capturar ruido de F2. Es el sobreajuste que queremos evitar.
- **Conclusión:** la destilación sirve para tener **un modelo único mejor** (producto), no para subir el ensamble.
  - Para el ensamble, la regla a probar es **reemplazar** cada familia por su versión destilada, sin agregar ambas: mismo número de miembros, fijado por regla. Queda en `TODO_MODELO.md`.
- **Decisión para R12:** destilar con α = 0.3, elegido por F1, y probar α = 0.1 para cerrar la curva.

### 5.6 R12: lo que no se había probado (`train/ronda12.py`, `modelo_r12.py`)

| Configuración | Hipótesis |
|---|---|
| `r12_moe_fis` | **Variables compuestas** del GFS: log de la velocidad, log de la presión de vapor, vorticidad, divergencia, advección de T y RH, log \|∇T\|. Marcan convergencia y frentes. |
| `r12_moe_deep` | **Más profundidad** a 3 km: 8 bloques ConvNeXt 7×7 en lugar de 3 bloques 3×3. El 50% del error del viento es de escala chica. |
| `r12_moe_unet` | **U-Net ConvNeXt** a 70×35, 35×18 y 18×9. El nivel grueso ve todo el dominio. |
| `r12_moe_emb` | **Embebido aprendido por celda** (16 canales): la respuesta de cada valle al flujo, no solo su sesgo. |
| `r12_moe_{fis,deep,unet}_distill` | Lo mismo con destilación α = 0.3. ¿Se suman? |
| `r12_moe_distill_a1` | α = 0.1, para cerrar la curva de dosis. |
| `r12_moe_born2` | **2.ª generación**. El maestro2 suma al pool los alumnos destilados de R10/R11 con α = 0.5, fijados por regla. |

**Verificado** (`train/test_r12.py`):
- Con las opciones apagadas, el modelo es igual a R9.
- Vorticidad, divergencia y advección dan con el signo físico.
- `Corrida12` (producto) reproduce exacto las predicciones del entrenamiento.

**Resultados** (mismo protocolo forward; control `r8_moe_ctrl` 0.4757; mejor destilado previo `r11_moe_distill_a3` 0.4835):

| Configuración | F0 | F1 | F2 | **Media** | RMSE F0 (RH, T, U, V) | Contra su referencia |
|---|---|---|---|---|---|---|
| **`r12_moe_unet_distill`** | **0.4859** | **0.4810** | **0.5025** | **0.4898** | **8.63, 0.843, 1.590, 1.490** | **+0.0063 contra distill α 0.3, gana en los 3 folds; +0.0141 contra el control** |
| `r12_moe_distill_a1` (α 0.1) | 0.4794 | 0.4709 | 0.4999 | 0.4834 | 8.88, 0.858, 1.609, 1.495 | ≈ α 0.3: la curva se aplana |
| `r12_moe_born2` (2.ª generación) | 0.4806 | 0.4738 | 0.4952 | 0.4832 | 8.90, 0.858, 1.603, 1.488 | ≈ α 0.3: no suma |
| `r12_moe_fis_distill` | 0.4759 | 0.4699 | 0.5014 | 0.4824 | 9.20, 0.861, 1.608, 1.496 | −0.001 |
| `r12_moe_deep_distill` | 0.4801 | 0.4721 | 0.4951 | 0.4824 | 8.98, 0.854, 1.601, 1.491 | −0.001 |
| `r12_moe_fis` | 0.4671 | 0.4612 | 0.4948 | 0.4744 | 9.28, 0.867, 1.647, 1.525 | −0.001 contra el control |
| `r12_moe_deep` | 0.4694 | 0.4645 | 0.4873 | 0.4737 | 9.05, 0.869, 1.651, 1.520 | −0.002 |
| `r12_moe_unet` | 0.4731 | 0.4623 | 0.4834 | 0.4729 | 8.78, 0.861, 1.635, 1.532 | −0.003 |
| `r12_moe_emb` | 0.4685 | 0.4604 | 0.4834 | 0.4708 | 8.82, 0.872, 1.650, 1.544 | −0.005 |

**Lectura:**
- **La U-Net ConvNeXt sola no ayuda (−0.003). Con destilación es el mejor modelo de la línea (+0.0063 sobre la destilación sola).**
  - Hipótesis: con el objetivo WRF crudo, la capacidad extra se gasta en memorizar el ruido de escala chica.
  - Con el objetivo suavizado por el maestro, esa capacidad sirve para la estructura multiescala.
  - Es una **interacción**: no se ve probando cada idea por separado.
- **Mejora las 4 variables en F0.** RH 8.88 → 8.63 y T 0.858 → 0.843 contra α 0.3; U y V quedan en lo mejor de la línea.
- **Cierra ~62% de la distancia** entre un modelo solo (F0 0.4727) y el ensamble (0.494), con el costo de inferencia de un modelo.
- **Dosis:** α 0.1 ≈ α 0.3, así que la curva se aplana. **2.ª generación:** no suma, y el maestro con pesos del ensamble baja de prioridad.
- **Descartado:**
  - El embebido por celda (−0.005) sobreajusta: el sesgo por hora y píxel ya cubre lo estático.
  - La profundidad plana no ayuda; la U-Net sí, porque su nivel grueso ve todo el dominio.
  - Las variables compuestas `fis` quedan neutras, salvo F2.
- **Cautela:** salió de 9 configuraciones y la semilla mueve ±0.0025. **R13** (`train/ronda13.py`) repite la configuración con las semillas 1 y 2 antes de promoverla.

### 5.7 R13: verificación con semillas y ensamble final del día (`train/ronda13.py`, `train/promedio.py`)

**`r12_moe_unet_distill` con 3 semillas** (misma configuración; promedio simple, sin pesos):

| Semilla | F0 | F1 | F2 | Media |
|---|---|---|---|---|
| 0 (R12) | 0.4859 | 0.4810 | 0.5025 | 0.4898 |
| 1 | 0.4839 | 0.4830 | 0.4992 | 0.4887 |
| 2 | 0.4829 | 0.4820 | 0.4976 | 0.4875 |
| Media de las 3 corridas | 0.4842 | 0.4820 | 0.4998 | 0.4887 ± 0.0009 |
| **Promedio de las 3 predicciones** | **0.4907** | **0.4891** | **0.5071** | **0.4956** |

RMSE F0 del promedio: RH 8.55, T 0.834, U 1.573, V 1.480.

- **La ganancia es real.** La peor semilla (0.4875) supera al mejor individual anterior (`r11_moe_distill_a3`, 0.4835), y la variación entre semillas es de ±0.001.
- **Promediar 3 semillas suma +0.007** sobre una semilla sola. Con eso un modelo de producto de 3 redes queda a ~0.005 del ensamble de 36 miembros (F1 0.4891 contra 0.4949).

**Ensamble adaptativo final del día** (mismo método que §5.3; elegido por F1):

| Grupo | Miembros | F1 (selección) | F0 | RH | T | U | V |
|---|---|---|---|---|---|---|---|
| R6aprox (campeón reproducido) | 13 | 0.49294 | 0.49243 | 8.459 | 0.829 | 1.565 | 1.485 |
| R6aprox + R8/R9 | 25 | 0.49323 | 0.49410 | 8.469 | 0.825 | 1.560 | 1.477 |
| **R6aprox + R10–R13 (elegido)** | 36 | **0.49490** | **0.49537** | 8.465 | 0.823 | 1.557 | 1.471 |
| all | 48 | 0.49487 | 0.49575 | 8.467 | 0.822 | 1.555 | 1.471 |
| Solo R8–R13 (+ control) | 36 | 0.49029 | 0.49652 | 8.442 | 0.823 | 1.560 | **1.461** |
| *Campeón R6 original (86, otra máquina)* | *86* | *0.4928* | *0.4930* | *8.447* | *0.825* | *1.565* | *1.484* |

- **Contra el campeón reproducido:** F1 +0.0020 y F0 +0.0029, con U −0.007 y V −0.013.
- Con LB ≈ F0 + 0.014 (R3, R4 y R6), el estimado es **~0.509**, contra el 0.50721 actual del campeón.

**Submissions candidatas exportadas, sin enviar** (en la PC, `~/burrosmx-r8/train/runs/`):

| Archivo | Qué es | F1 | F0 | LB estimado |
|---|---|---|---|---|
| `submission_r8_final_plan_selected.csv` | Ensamble elegido por F1 (= `R6aprox_plus_R10aR12`) | 0.4949 | 0.4954 | ~0.509 |
| `submission_unet_distill_3semillas.csv` | U-Net destilada, 3 semillas (modelo de producto) | 0.4891 | 0.4907 | ~0.505 |

- Ambas tienen 646,800 filas, sin NaN y con rangos físicos. La diferencia RMS entre ellas es RH 1.6, T 0.19, U 0.27 y V 0.27.

### 5.8 Kaggle: el ensamble R13 en el leaderboard público

| Envío | F0 | LB público | LB − F0 |
|---|---|---|---|
| R3 | 0.4885 | 0.50303 | 0.0145 |
| R4 | 0.4905 | 0.50468 | 0.0142 |
| R6 (campeón) | 0.4930 | 0.50721 | 0.0142 |
| **R13 ensamble (`submission_ensamble_r13.zip`)** | **0.4954** | **0.50752** | **0.0121** |
| U-Net destilada, 3 semillas (modelo único) | 0.4907 | 0.49606 | 0.0054 |

**Lectura:**
- **Sube +0.0003** sobre el campeón. El F0 predecía +0.002.
- La relación LB ≈ F0 + 0.014 fue casi exacta en R3, R4 y R6 (±0.0002). **Esta vez se desvía −0.002**: la mejora de F0 (16–30 jun) no se trasladó al test público.
- **Hipótesis 1, cambio de régimen:** el test es julio, con 75% de horas de viento fuerte y 82% del este (el train, 33% fuerte). La ganancia de la destilación y la U-Net podría estar en el régimen de junio.
- **Hipótesis 2, ensamble de 36 miembros:** con muchos pesos por variable × hora × altura, el ajuste capta patrones de F2/F1 que no se repiten en julio.
- **Hipótesis 3, ruido del LB público:** solo es ~30% del test. ±0.002 cabe en ese ruido, y el privado (70%) puede ordenar distinto.
- **Diagnóstico hecho:** el modelo único `submission_unet_distill_3semillas.csv` (F0 0.4907) dio **0.49606** en el LB público. Su LB − F0 es 0.0054, contra ~0.014 de los ensambles.

**¿Por qué el ensamble aguanta y el modelo único no?** Análisis en `analysis/desacuerdo_test.py` y `analysis/regimen_val.py`, corridos en la PC.
- **No es un error del modelo.** En el test, la U-Net destilada es el modelo que **menos se aleja** del promedio del pool, igual que en F0: desacuerdo normalizado 0.115 en test contra 0.113 en F0. No tiene sesgos raros (|V| solo +1.2% sobre el pool).
- **Es la ventaja del promedio, que crece fuera de muestra.**
  - En F0, el ensamble le gana al modelo único por 0.005; en el LB, por 0.0115.
  - Con el régimen de julio, los errores propios de cada modelo crecen y se parecen menos entre sí. Al promediar se cancelan, y por eso el ensamble pierde menos que cualquier modelo solo.
  - La relación LB ≈ F0 + 0.014 se midió **solo con ensambles** (R3, R4, R6). No vale para un modelo solo.
- **Evidencia parcial en la validación.** Se marcaron las horas "tipo test" de F0 y F1: GFS fuerte (> tercil superior del train) y del este. Son el 69% del test y el 25% del train.

| Fold | Pool de 13, promedio simple | U-Net destilada ×3 | Ventaja del pool |
|---|---|---|---|
| F0, todas las horas | 0.4917 | 0.4906 | 0.0011 |
| F0, tipo test (35 h) | 0.4979 | 0.4938 | **0.0041** |
| F0, resto (77 h) | 0.4890 | 0.4893 | −0.0003 |
| F1, todas las horas | 0.4947 | 0.4891 | 0.0056 |
| F1, tipo test (57 h) | 0.4802 | 0.4765 | 0.0037 |
| F1, resto (63 h) | 0.5088 | 0.5015 | 0.0073 |

  En F0 la ventaja del pool se multiplica por 4 en las horas tipo test; en F1 no. Con 35–57 horas, la evidencia es parcial.
- **El R13 sumó poco por lo mismo:** sus miembros nuevos son destilados *del pool*. Son mejores solos, pero aportan poca diversidad, y la diversidad es lo que paga en julio.
- **Hallazgo aparte:** el **promedio simple** del pool de 13 da F1 0.4947 y F0 0.4917. Los pesos adaptativos sobre el mismo pool dan F1 0.4929 y F0 0.4924. Los pesos por variable × hora × altura no le ganan a un promedio simple: más complejidad sin ganancia y con riesgo de sobreajuste.
- **Consecuencias:**
  1. Para Kaggle, **priorizar diversidad sobre fuerza individual**.
  2. No reemplazar el ensamble por modelos únicos.
  3. Probar el promedio simple frente a los pesos adaptativos.
  4. Para el producto, usar un ensamble chico y diverso, no un solo modelo. El desacuerdo entre miembros sirve como **indicador de confianza**: crece en regímenes poco vistos.
- **Selección final:** marcar el campeón R6 (0.50721) y el ensamble R13 (0.50752). Kaggle usa en el privado la mejor de las seleccionadas, así que es una cobertura sin costo frente a R4 (0.50468).

### 5.9 Próximos pasos

1. **Kaggle:** seleccionar R13 (0.50752) y el campeón R6 (0.50721) como envíos finales. No usar modelos únicos.
2. **Producto:** ensamble chico y diverso con promedio simple, con la U-Net destilada como un miembro más (no sola). Mostrar el desacuerdo entre miembros como confianza.
3. **Integración (máquina del compañero):** evaluar el pool de 86 + R8–R13 con `adaptativo_r7.py`.
4. Lista completa de pendientes: [TODO_MODELO.md](TODO_MODELO.md).

## 6. Criterios

- Descontar la variación de hardware/semilla (~0.002 por fold) antes de declarar una mejora.
- Promover una idea si mejora la media de los 3 folds **y** F1 (selección), o si entra al ensamble adaptativo en la máquina del compañero.
- No elegir por leaderboard. Conservar R4 y R6.

## 7. R14 (implementada; resultados pendientes)

Ver `LEEME_RONDA14.md` y `docs/AUDITORIA_R14.md`. Integración de R6 original + R8–R13 manteniendo reproducción RTX2060 separada, comparación uniforme/familia/global/hora-altura/régimen y reemplazo 1:1. Cabeza multiplicativa de viento, FiLM diario, predicción conjunta de 24 h, proyección 2D regularizada y regresión local, transferencias de destilación con controles emparejados. 76 configuraciones, 228 corridas previstas (306 si se completa R7). Las pruebas sintéticas pasaron; no constituyen resultados reales ni promoción. Umbral fuerte-este fijado con train F2, sin consultar test. Mantener R6/R13 seleccionados hasta decisión del equipo.
