# Prompt para continuar (ronda 14 en adelante)

Copiar todo el bloque de abajo como primer mensaje al agente, o seguirlo a mano.

---

Vas a continuar la línea de modelado de BurrosMX para el Hackathon IA PUCP 2026 (Kaggle `hackathon-ia-pucp-2026`):
- **Entrada:** GFS (N, 17, 13, 4).
- **Salida:** WRF (N, 70, 35, 4), variables RH, T, U, V.
- **Métrica:** 1 − mean(RMSE_v / [25.360, 2.0652, 2.6776, 2.0876]), solo en las horas 00, 03, …, 21 UTC.

## 1. Rama

1. Parte del **último commit de `ml/burrosmx-r8`**: `git fetch origin && git checkout -b ml/burrosmx-r14 origin/ml/burrosmx-r8`.
2. Trabaja solo en tu rama nueva. No toques `main` ni `ml/burrosmx-r6`.

## 2. Lee primero, en este orden

1. `docs/TODO_MODELO.md`: **reglas contra el sobreajuste** y lista priorizada de pendientes. Es tu plan de trabajo.
2. `docs/INVESTIGACION_R8_R9.md`:
   - §2: diagnóstico del error del viento. El 50% es de escala chica y el 74% es de velocidad, y el test es otro régimen: 75% de horas con viento fuerte y 82% del este.
   - §5: resultados de R8 a R13.
   - **§5.8: diagnóstico del leaderboard.** El modelo único da mucho menos que el ensamble fuera de muestra. Léelo antes de proponer nada.
   - §6: criterios.
3. `LEEME_RONDA8.md`: cómo funcionan las colas `train/ronda8.py` … `ronda13.py`, reanudables, y los artefactos de cada corrida.
4. `LEEME_RONDA7.md` y `LEEME_RONDA6.md`: tu línea anterior y el protocolo del campeón R6.
5. `GUIA_EQUIPO.md`: instalación, datos y token de Kaggle.
6. `REPORTE_PRODUCTO.md`: lo que necesita el producto (65% de la nota).

## 3. Estado actual (29 nov)

| Envío | F1 (selección) | F0 | LB público |
|---|---|---|---|
| **Ensamble R13** (36 miembros: R6 reproducido + R8–R13) | 0.4949 | 0.4954 | **0.50752** |
| Campeón R6 (86 miembros) | 0.4928 | 0.4930 | 0.50721 |
| U-Net destilada, 3 semillas (modelo único) | 0.4891 | 0.4907 | 0.49606 |

- **Seleccionados para el privado:** R13 y R6.
- **Mejor modelo individual:** `r12_moe_unet_distill` (`modelo_r12.py`, `--deep_r12 unet` + `--distill_r10` con α = 0.3), 0.4887 ± 0.0009 en 3 semillas.
  - Es mejor solo, pero en el leaderboard pierde contra cualquier ensamble.
  - **Lección:** fuera de muestra (julio), la diversidad vale más que la fuerza individual.
- **Hallazgo:** el promedio simple del pool de 13 (F1 0.4947) empata o supera a los pesos adaptativos por variable × hora × altura (F1 0.4929).

## 4. Datos y pesos de la PC con la RTX 2060

Hay dos zips. **Descomprímelos en la raíz del repo**:

| Zip | Contenido |
|---|---|
| `BurrosMX_R8_R13_pesos_resultados.zip` | `train/runs/r8_*…r13_*` (folds y `full_`): `model.pt`, `stats.npz`, `args.json`, `result.json`, `DONE` |
| | `pc2060_repro/`: el R6 reproducido en la 2060. **No lo copies a `train/runs/`**: se llama igual que tus originales `r6_*`/`n_*` y los pisaría |
| | `pc2060_resultados/`: reportes y planes del ensamble, pools del maestro, logs y las 2 submissions candidatas |
| `BurrosMX_R8_R13_predicciones.zip` | `val_pred.npy`/`val_times.npy` de cada fold y `test_pred.npy` de cada full de R8–R13 |
| | `maestro*_f*.npy`, los maestros de destilación por fold. Hacen falta para reentrenar destilados |

Antes de seguir:
- Corre `python train/test_r12.py`. Comprueba la paridad con R9, el signo físico de las compuestas y las formas.
- La inferencia de producto de cualquier modelo R6–R12 es `modelo_r12.Corrida12(carpeta).predecir(X, times)`. Tiene paridad exacta con el entrenamiento si se le pasa el contexto completo de horas.

## 5. Reglas (no negociables)

- **Protocolo forward:**
  - F2 = 16–31 may, F1 = 1–15 jun, F0 = 16–30 jun.
  - Cada fold entrena solo con datos anteriores al fold menos 24 h.
  - Métrica oficial con denominadores fijos, solo horas Kaggle.
- **Selección solo con F1.** F0 es diagnóstico y se mira al final. **No elegir por leaderboard.** Usa el LB solo para diagnosticar, con pocos envíos.
- **Un cambio se promueve si:**
  - mejora la media de los 3 folds **y** F1;
  - el signo se repite en otra semilla o familia.
  - La semilla mueve ±0.0025: una corrida suelta no es evidencia.
- **No usar el GFS ni nada del test para entrenar** (decisión del equipo; pendiente revisar reglas). Sin datos externos.
- **No reemplazar al campeón** sin evidencia en el ensamble. El modelo final debe poder correr en el producto (`Corrida12` o equivalente).
- No repetir hipótesis descartadas (tabla al final de `docs/TODO_MODELO.md`) sin una hipótesis nueva.
- Todo automatizado y reanudable: una cola `train/rondaNN.py` como las anteriores, con `--dry-run` y `--resumen`.
- **Commits locales, sin "Co-Authored-By" ni menciones a asistentes.** Push al cerrar cada fase.

## 6. Qué hacer (en orden, desde `docs/TODO_MODELO.md`)

1. **Integración con tu pool de 86.**
   - En `train/adaptativo_r7.py`, agrega los prefijos `r8_`…`r13_` a `discover()`.
   - Agrega el grupo `R6_plus_R8R13` (tus 86 + los de R8–R13).
   - Compara contra el R6 por F1 y mira F0 al final.
2. **Promedio simple contra pesos adaptativos** sobre pools fijados por regla (todo el pool, una familia por tipo, etc.):
   - promedio simple;
   - pesos solo por variable;
   - pesos por variable × hora × altura.
3. **Validación "tipo test" como segundo criterio** (`analysis/regimen_val.py`): horas de F0/F1 con GFS fuerte del este. Es el 69% del test y el 25% del train. Repórtala junto a F1 en todas las tablas.
4. **Diversidad antes que fuerza:**
   - semillas de los miembros más diversos;
   - familias distintas entre sí (ridge, operador, warp, analogs, GNN);
   - U-Net + destilación en otras familias.
   - Reemplazar miembros, no sumar más miembros del mismo tipo.
5. **P3, pesos del ensamble por régimen de viento**, con pocos regímenes y regularizado hacia los pesos globales. **P4, latente del día.**
6. **Para el producto:** ensamble chico (3–5 modelos diversos, promedio simple). El desacuerdo entre miembros sirve como indicador de confianza.

## 7. Entregables de la ronda

- `LEEME_RONDA14.md`: hipótesis, configuraciones y comandos.
- Tabla de resultados: F0/F1/F2/media, RMSE por variable, validación tipo test y la referencia contra la que se compara.
- Sección nueva en `docs/INVESTIGACION_R8_R9.md` y actualización de `docs/TODO_MODELO.md`: marca lo hecho, agrega lo nuevo y mueve lo descartado a la tabla de "no repetir".
- Si hay un candidato a Kaggle: el CSV exportado con su F1/F0. **No lo envíes sin acuerdo del equipo.**
