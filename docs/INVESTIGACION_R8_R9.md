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

## 5. Criterios

- Descontar la variación de hardware/semilla (~0.002 por fold) antes de declarar una mejora.
- Promover una idea si mejora la media de los 3 folds **y** F1 (selección), o si entra al ensamble adaptativo en la máquina del compañero.
- No elegir por leaderboard. Conservar R4 y R6.
