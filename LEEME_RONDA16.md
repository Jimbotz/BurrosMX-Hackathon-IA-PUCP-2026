# BurrosMX R16 — Especialización por variable y maestros temporales cross-fit

## Evidencia de partida (30 nov 2026)
R15: 144 CV completas, 2 full completos. Selección: 80% R14_pre (121 miembros) + 20% media de `r15_warp_ssl_s0/s1`. F1 0.4951582794 (+0.0010894135); F2 tardío 0.5171013176 (+0.0012710158); F0 0.4958962857 (+0.0003455707); F1_like 0.4801320106 (+0.0000328763). Score público confirmado anterior R13 0.50752; R14/R15 todavía no confirmados en leaderboard. El log no contiene hora de finalización; usar LastWriteTime del CSV. Las mejoras de especialistas de R15 frente al control eran parciales (107/144) en la conversación anterior; no asumir cifras emparejadas definitivas sin r15_paired.csv final.

## Hipótesis y diseño
86 configuraciones × 3 folds = 258 CV, más 12 maestros internos (270 corridas antes de full). Todos GPU, reutilizando arquitectura Research14 y la cola R14; CPU calcula ensambles. No se reentrena indiscriminadamente el pool anterior. No se repiten FiLM, Daily, matriz sin distilar, ni bandas low/high.

| Línea | Configs | CV |
|---|---:|---:|
| Especialistas RH/T/U/V con U-Net + destilación | 32 | 96 |
| Especialistas U/V sin destilación | 16 | 48 |
| Cross-fit para viento o 4 variables | 16 | 48 |
| Maestro original en la misma cobertura parcial (control) | 16 | 48 |
| Warp SSL 4/16 épocas | 4 | 12 |
| MoE U-Net general, control local | 2 | 6 |
| Total | 86 | 258 |

Folds oficiales: F2 16–31 mayo; F1 1–15 junio; F0 16–30 junio. Train anterior al inicio del fold menos 24 h. Métrica fija Kaggle y horas UTC divisibles por 3. Todos usan SWA, no selección de época por validación. Cada especialista tiene `--vw` con máscara explícita, y no podrá participar en canales ajenos. El score general de especialistas no sirve para medir su objetivo. Se mantienen los mismos cuatro inputs GFS. No hay arquitectura de cuatro decoders ni PCGrad implementada.

## Cross-fit
12 maestros nuevos: MoE, Warp y Operator, seed 0, sin destilación, para cuatro ventanas internas (16–31 marzo, 1–15 abril, 16–30 abril, 1–15 mayo). Cada maestro se entrena solo antes del inicio de su ventana menos 24 h. Se reutilizan controles R14 seed0 de esas tres familias en los folds oficiales. Para cada estudiante se promedian únicamente maestros de familias distintas (Dilated usa las tres). Se verifican args, fechas, shapes, DONE y ausencia de destilación en maestros. Solo se incorporan filas dentro del fit del estudiante; filas no cubiertas conservan WRF real. Se exige cobertura mínima del 20%. No se usan datos externos ni test para ajustar. `r16_teacher_manifest.json` documenta fuentes y cobertura. Se guardan 16 maestros OOF y 4 maestros originales con la misma máscara temporal. El control equipara cobertura pero no arquitectura/calidad del maestro; por tanto una diferencia no identifica causalmente solo el efecto de cross-fit. No se afirma que estas ventanas sean una evaluación independiente para selección del ensamble.

## Selección
Reconstruye la receta ganadora R15 en F2 temprano, F2 completo y, tras fijar selección, F2+F1. Se comprueba paridad con los scores registrados de R15 a tolerancia 1e-6. F2 temprano (16–22 mayo) ajusta pesos, 23 mayo gap, F2 tardío (24–31 mayo) evalúa; F2 completo ajusta pesos para F1. Comparaciones marginales por variable, familia, máscaras válidas y proporciones 5/10/20/35%. Se consideran además especialistas R15, SSL R15 no incluido en base y regresión local R14. El grupo candidato debe estar completo; no se eligen semillas por F0. Se prueba una composición disjunta RH/T/U/V, seleccionando las piezas mediante F1 y F2 tardío. Criterio predefinido: delta F1 >= 0.0002, delta F2 tardío > 0, delta F1_like >= -0.0003. Se escoge mayor F1 entre elegibles. Es una búsqueda exploratoria múltiple, no prueba de significancia. F0 no se usa para elegir receta, pero ya fue observado en rondas anteriores y la tabla individual lo incluye. Si no se promueve, se conserva R15; nunca se envía a Kaggle automáticamente. Si hay candidato, F0 se evalúa después de fijar receta y se reentrenan solo miembros faltantes. Export verifica 646800 filas, ids exactos, valores finitos y RH [0,100]. La inferencia sigue usando Corrida14, aplicando los pesos y máscaras del plan. No se afirma integración con el producto.

## Ejecución (PowerShell, raíz del repo, entorno activo)
Crear rama desde R15: `git switch -c ml/burrosmx-r16` (si existe, `git switch ml/burrosmx-r16`). Extraer ZIP en raíz. No reemplaza scripts anteriores. Mantener train/runs y data intactos. Requiere R14/R15 completos, `r14_pre_plan.json`, `r14_pre_inventory.json`, `r14_final_inventory.json`, `r15_meta_report.json`, `r15_meta_plan.json`, los maestros originales y todos los artefactos base. No iniciar dos entrenamientos GPU simultáneamente. Se recomiendan >=18 GB de RAM disponible y >=15 GB de disco libre. Revisar `python -m pip check`.

```powershell
python train/test_r16.py
python train/maestros_r16.py --dry-run
python train/ronda16.py --dry-run --cpu-threads 24 --gpu-threads 4 --max-batch 8
git add -- LEEME_RONDA16.md train/exp_r16.py train/ronda16.py train/maestros_r16.py train/adaptativo_r16.py train/inicio_r16.py train/test_r16.py
git diff --cached --stat
git commit -m "R16 per-variable specialists and forward cross-fit distillation"
git push -u origin ml/burrosmx-r16
python -u train/inicio_r16.py --hours-cv 48 --hours-full 24 --cpu-threads 24 --gpu-threads 4 --max-batch 8
```

12 maestros y 258 validaciones en dry-run. El presupuesto CV incluye maestros; es límite para lanzar tareas, no límite duro de ejecución. Si falla una corrida o se agota presupuesto, se detiene antes de seleccionar. Repetir el mismo comando para reanudar, o `--skip-teachers` si todos los archivos OOF y controles parciales están completos; `--skip-cv` únicamente tras terminar las 258 CV. No borrar checkpoints. Para diagnóstico CPU opcional sin nuevas redes: `python -u train/adaptativo_r16.py --existing-only --threads 24` (plan separado, no lo aplica al campeón ni genera CSV). Preferible no competir por RAM con el entrenamiento de maestros. El resumen `python train/ronda16.py --resumen` puede tardar y consume RAM; no hace falta ejecutarlo repetidamente.

## Resultados
`r16_timing.json` (fecha y hora de inicio y fin de etapas); `r16_teacher_manifest.json`; `r16_individual.csv`; `r16_paired.csv`; `r16_meta_candidates.csv`; `r16_meta_inventory.json`; `r16_meta_selection.json`; `r16_meta_report.json`; `r16_meta_plan.json` (si promueve); `submission_r16_meta_plan_selected.csv` (si full/export completo). Archivar solo CSV/JSON r16_* y r15_*; no publicar datos, pesos o predicciones sin acuerdo. Los resultados de R15 no se sobrescriben.

## Pruebas y límites
Se compiló todo, se simuló la cola completa, se verificaron máscaras, particiones OOF, cobertura, cálculo Gram y combinación disjunta con datos sintéticos. Se entrenó una variante Warp CPU durante una época con fold interno, maestro parcial y pérdida V, y Corrida14 reprodujo predicciones de validación (máxima diferencia 0). No se dispone de NPZ ni predicciones reales en el entorno de creación, ni de CUDA; no se ejecutó la selección completa sobre datos oficiales. La comprobación de paridad R15 es obligatoria en la máquina del usuario. No se garantiza mejora en Kaggle. Prioridad posterior: si no hay ganancia, ampliar cortes temporales para selección, corrector convolucional verdaderamente OOF, o entrenamiento multitarea con gradientes en conflicto; no repetir ramas fallidas sin hipótesis nueva.
