# BurrosMX — Ronda 3

Paquete incremental para el repositorio que ya contiene las rondas 1 y 2. Extraer en la raíz (junto a `modelo.py`), **no** borrar `train/runs/`, no reemplazar ningún archivo anterior. Requiere `.venv` ya configurado y los cuatro archivos de Kaggle en `data/`. Sin dependencias nuevas. No descarga datos ni envía submissions.

## Inicio rápido (PowerShell, laptop conectada)

```powershell
python train/ronda3.py --dry-run
powershell -ExecutionPolicy Bypass -File .\INICIO_RONDA3.ps1 -HorasCV 8 -HorasFull 4 -MaxBatch 32
```

`--dry-run` debe listar 93 corridas si ninguna R3 se completó. El script PowerShell primero calcula ensambles de los 25 modelos guardados, genera alternativas, entrena R3, resume, compara ensambles con modelos nuevos, reentrena solo los integrantes requeridos con todo el train y escribe CSV. El presupuesto CV/full deja acabar la corrida que está activa. Puede terminar antes; no es un cronómetro de 12 horas. No ejecutar otro orquestador simultáneamente. Mantener mismas opciones al reanudar; no mezclar folds con batch distinto. Para omitir el diagnóstico previo al reanudar, añadir `-SinPre`. Para detener después de CV, `-SoloCV`. Si una corrida falla, mirar `train/runs/<nombre>/console.log`; la cola continúa. Si faltan modelos full, export solo genera candidatos completos y muestra los faltantes. Reanudar con el mismo comando. Si persiste CUDA OOM, conservar los resultados existentes y tratar las variantes afectadas como incompletas; cambiar batch requiere reiniciar todos los folds de esa variante con otro nombre/configuración consistente. El max-batch 32 es un ensayo; la mayoría usa 16, algunos 8 y solo tres usan 32. El umbral 4 GiB de RAM se comprueba antes de lanzar un proceso, no limita su pico. Revisar GPU, RAM y temperatura de CPU al inicio. 15 GiB libres son razonables, no una garantía.

## Manual

```powershell
python -u train/adaptativo_r3.py --tag r3_pre
python -u train/adaptativo_r3.py --submission train/runs/r3_pre_plan.json
python -u train/ronda3.py --hours 8 --max-batch 32 --cpu-threads 8 --gpu-threads 3
python train/resumen_noche.py
python -u train/adaptativo_r3.py --include-r3 --tag r3_final
python -u train/ronda3.py --mode full --plan train/runs/r3_final_plan.json --hours 4 --max-batch 32 --cpu-threads 8 --gpu-threads 3
python -u train/adaptativo_r3.py --submission train/runs/r3_final_plan.json
```

## Experimentos

25 variantes neuronales: combinaciones de mejores arquitecturas, atención temporal causal, semillas, batch, ancho 128, regularización, sesgo reciente, cuatro modelos Td (predicen punto de rocío y temperatura, calculan RH y entrenan con pérdida en unidades físicas + auxiliar Td). La atención causal se refiere al bloque temporal; las medias diarias GFS siguen incluyendo horas futuras disponibles del pronóstico. Seis variantes CPU: cuatro LightGBM físicos (gradientes regionales, advección aproximada, divergencia/vorticidad, viento paralelo/perpendicular a pendiente), LightGBM con más muestras y Ridge más regularizado. 31 configuraciones × 3 folds = 93 corridas. Todos los nombres empiezan `r3_`. Los modelos físicos usan aproximaciones meteorológicas, no resuelven las ecuaciones WRF.

## Ensamble

`adaptativo_r3.py` lee predicciones de validación fuera de muestra con fechas comprobadas; solo incluye configuraciones con tres folds completos. Ajusta con f2, selecciona global y adaptativo con f1, reestima con f1+f2, reporta f0 exploratorio. Compara pesos globales, por hora (bloques de 3h UTC), elevación (0–1000, 1000–3000, >=3000 m), ambos, con regularización hacia el global y corrección aditiva pequeña. El Gram de errores selecciona sin aplicar el recorte final de RH; el reporte f0 recalcula exactamente con recorte. Los folds ya se han consultado repetidamente, no son prueba ciega. No usa etiquetas de test ni leaderboard para elegir hiperparámetros. Compara R2 original (pesos de `pesos_ronda2.json`) y dos alternativas uniformes. El CSV de referencia no se modifica.

Resultados `train/runs/`:
- `r3_pre_report.csv`, `r3_pre_candidates.csv`, `r3_pre_plan.json` y `submission_r3_pre_plan_{global,adaptive,core6,r1_uniforme}.csv`.
- `r3_final_report.csv`, `r3_final_candidates.csv`, `r3_final_plan.json` y `submission_r3_final_plan_{global,adaptive,core6,r1_uniforme}.csv`.
- `resumen_noche.csv` incluye modelos anteriores y nuevos.

Los planes contienen pesos y correcciones exactas para el producto. Guardarlos junto a las carpetas de los modelos necesarios. `ensemble_r3.predecir(X,t,st,plan,raiz,candidate='adaptive',device='cuda')` carga miembros secuencialmente y aplica el mismo ensamble. `raiz` apunta a la carpeta que contiene `full_*`, no requiere train.npz. Para un producto final medir latencia, verificar paridad con test y tratar horas intermedias (usan el bloque UTC de 3h correspondiente). El modelo Kaggle seleccionado y el del producto deben coincidir. 

## Verificación y limitaciones

Compilación Python, 93 comandos de dry-run, forward/backward de arquitecturas combinadas, prueba de Td e inversión, un entrenamiento neuronal sintético y LightGBM físico sintético, ajuste adaptativo con tres folds sintéticos, comprobación Gram frente a cálculo directo e inferencia guardada del modelo Td y del ensamble mixto realizados en CPU. No se ha entrenado R3 con datos reales ni comprobado CUDA/PowerShell en Windows en este entorno. El ZIP no contiene datos, predicciones, pesos ni archivos originales. No garantiza mejora del leaderboard. No usar pseudoetiquetas ni datos externos. El informe del compañero no incluye sus predicciones originales; pedir su CSV y predicciones de validación alineadas antes de mezclar.
