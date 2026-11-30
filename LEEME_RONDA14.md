# BurrosMX — R14: integración, física del viento y predicción diaria

Paquete incremental para el snapshot `ml/burrosmx-r8` que ya contiene R8–R13. No reemplaza `main`, los modelos de R1–R13 ni las submissions. No requiere datos externos ni predicciones de equipos ajenos. No envía a Kaggle automáticamente.

## Estado y reglas

- Campeón público: R13, 0.50752 (R6: 0.50721). Ambos permanecen seleccionados hasta decisión del equipo.
- 76 configuraciones R14, 228 validaciones (186 GPU, 42 CPU). Opcional: `--include-r7` añade hasta 78 validaciones R7 pendientes, total 306 tareas antes de omitir DONE. R7 no tiene resultados documentados en los ZIP recibidos.
- F2 16–31 mayo, F1 1–15 junio, F0 16–30 junio, purga de 24 h. Métrica fija [25.360,2.0652,2.6776,2.0876], horas UTC múltiplos de 3. Entrenamiento R14 CV no abre test.npz; full lo abre para inferencia (en exp_r14 se prepara antes de optimizar, pero no entra a ajustes ni pérdidas).
- Comparar media de folds y F1, repetir el signo en semillas/familias; F0 es exploratorio y se consulta al final de la selección del ensamble. No usar leaderboard para escoger configuraciones. Los tres folds ya se consultaron históricamente. El F2 de ensambles ajustados allí no es una evaluación independiente.
- Régimen tipo test: viento medio de GFS de 5×5 celdas centrales (indices 6:11, 4:9), U<0 y velocidad por encima del tercil superior de **horas Kaggle del entrenamiento F2**. Umbral fijo para todo R14. Por eso los recuentos pueden diferir de los publicados en analysis/regimen_val.py, cuyo umbral usa todo train. No se consulta test para establecerlo.

## Preparación Windows PowerShell

En tu copia actual, con `.venv` activo y sin procesos de entrenamiento:

```powershell
git status --short
git fetch origin
git switch -c ml/burrosmx-r14 origin/ml/burrosmx-r8
```

Si la rama ya existe: `git switch ml/burrosmx-r14`. Si hay cambios locales que impiden cambiar, guárdalos en la rama donde corresponden; nunca `reset --hard` ni `clean -fdx`. Extrae este ZIP en la raíz después de cambiar. Los directorios ignorados de runs deben conservarse. Se incluye `.gitignore` del snapshot con exclusiones adicionales para transferencias privadas.

Importar **los dos ZIP privados** del compañero desde su ubicación real, primero simular:

```powershell
$z1 = "$env:USERPROFILE\Downloads\BurrosMX_R8_R13_pesos_resultados.zip"
$z2 = "$env:USERPROFILE\Downloads\BurrosMX_R8_R13_predicciones.zip"
python train/importar_r14.py $z1 $z2
python train/importar_r14.py $z1 $z2 --apply
```

El importador admite `train/runs/r8_...r13_`, `full_r8_...full_r13_`, maestros y las carpetas `pc2060_repro` y `pc2060_resultados`. No copia R1–R7 originales. Si un archivo existe, compara SHA256 y aborta la importación ante conflictos; no sobrescribe. Revisar archivos omitidos si tu compañero usó otra estructura de ZIP. Mantener `pc2060_repro` separado. Los ZIP de ramas por sí solos no contienen los pesos.

```powershell
python -m pip check
python -c "import torch,scipy,pandas,numpy,psutil,threadpoolctl,sklearn; print(torch.__version__,torch.cuda.is_available())"
python train/test_r12.py
python train/test_r14.py
python train/adaptativo_r14.py --check --threads 27
python train/ronda14.py --dry-run --cpu-threads 27 --cpu-workers 3 --gpu-threads 4 --max-batch 8
```

`--check` escribe `r14_pre_inventory.json`; exige todos los miembros originales del campeón R6 y muestra exclusiones explícitas. R13 congelado exige predicciones de su reproducción y sus nuevas corridas. Si no están, se omite R13 congelado (no se sustituye con R6 original). Los demás candidatos completos se pueden analizar. Para destilación verificar `train/runs/maestro_f2.npy`, `maestro_f1.npy`, `maestro_f0.npy`, `maestro_ffull.npy`. Si falta alguno, la cola marca pendiente solo las corridas afectadas; recuperarlo del compañero, no generar uno diferente bajo el mismo nombre. `maestro2_ffull.npy` puede hacer falta si se intenta recuperar un full R12 antiguo de segunda generación.

## Lanzar todo

```powershell
python -u train/inicio_r14.py --hours-cv 48 --hours-full 24 --cpu-threads 27 --gpu-threads 4 --cpu-workers 3 --max-batch 8
```

Tres workers CPU ×9 hilos y uno GPU ×4 en CPU de 32 hilos lógicos. RAM mínima disponible al lanzar: 6 GiB (no límite de pico). Recomendado comenzar con ≥18 GiB disponibles; cerrar otras apps, mantener ventilación y alimentación. Batch diario=1 día, otros GPU ≤8 horas individuales por batch. No subir batch de entrada sin probar VRAM. Presupuesto es máximo para iniciar tareas, no duración mínima ni límite estricto de proceso activo; la optimización de ensambles y exportación van fuera de presupuesto. Si falta RAM o aparecen fallos, revisar logs y reanudar con mismos argumentos para checkpoints. Para menos RAM, usar 2 workers (p.ej. 26 hilos totales), pero evitar cambiar los argumentos de una corrida que tiene `resume.ckpt`.

Fases: (1) integración previa sin entrenamiento y CSV si sus full existen; (2) cola CV nueva; (3) reoptimización final con nuevas corridas completas; (4) full de miembros nuevos requeridos; (5) exportación selected y conservative si están completos. Si falta un full original R6/repro, recuperar el original; no se recrea automáticamente bajo el mismo nombre. Candidatos no se promocionan ni se envían automáticamente.

Opcional `--include-r7` para ejecutar también las corridas R7 pendientes: añade 78 tareas como máximo. Los scripts R7 son heredados y preprocesan entradas test durante CV sin usarlas en el ajuste; R14 CV es más estricto. `--skip-pre` evita recomputar integración previa; `--skip-cv` retoma selección/full tras revisar las validaciones. Los `DONE` requieren args/result y archivo de predicción; no se repiten. CPU recomienza una corrida incompleta; GPU conserva checkpoint por época. Si cambias un argumento de un checkpoint, renombra o archiva la corrida antes de reiniciar.

## Hipótesis y grupos

| Grupo | Configuraciones | Corridas | Justificación |
|---|---:|---:|---|
| Controles aditivos emparejados, cuatro familias ×2 semillas | 8 | 24 | Descontar ruido de semilla/hardware |
| Controles contexto diario, tres familias ×2 semillas | 6 | 18 | Aislar FiLM |
| Cabeza matriz 2×2, cuatro familias ×2 | 8 | 24 | Aceleración/giro local condicionado al GFS |
| Cabeza rotación/escala, dos familias ×2 | 4 | 12 | Estructura más restrictiva para extrapolar |
| FiLM diario, tres familias ×2 | 6 | 18 | Estado del día, modulación de capa fina |
| Destilación α=.3, cuatro familias ×2 | 8 | 24 | Replicar evidencia R11 con dosis y semilla |
| U-Net ConvNeXt destilada en esas familias ×2 | 8 | 24 | Aislar efecto multiescala a α fijo |
| Matriz + U-Net destilada (MoE/warp) | 2 | 6 | Interacción de física y maestro |
| Maestro solo U/V (MoE/warp) | 2 | 6 | Preservar supervisión real RH/T |
| Destilación axial/Haar/estado/varMoE | 4 | 12 | Familias R7, hipótesis nueva |
| Día conjunto 24 h GRU/Conv1d (2 semillas + destilado cada uno) | 6 | 18 | Dependencia temporal de toda la corrida |
| Proyección divergencia regularizada + sesgo | 6 | 18 | Nueva base física aproximada y control sin proyección |
| Regresión por celda de flujo + proyección opcional | 8 | 24 | Nueva familia estadística local |
| **Total** | **76** | **228** | 62 GPU, 14 CPU |

La matriz aprende ΔV=(M−I)V_GFS más un residual aditivo sobre base GFS+sesgo; coeficientes acotados con tanh, residual multiplicado por .5 (decisión experimental, no restricción física estricta). La variante rotación/escala usa matriz compleja de dos parámetros. FiLM usa un vector global de ocho slots UTC con máscara de ausencias; no equivale a predecir el día de una vez. Daily14 sí produce 24 mapas conjuntamente y usa pérdida en slots reales. La proyección resuelve min ||v−v0||² + λ||D v||² con diferencias centrales en interior y espesor heurístico; no impone conservación 3D ni sustituye WRF/WindNinja. Modelos CPU añaden sesgo horario del entrenamiento y opcionalmente regresión regularizada local, no son simuladores sin ajuste.

## Integración R6/R13

`train/adaptativo_r14.py`: Gram de errores por régimen×hora×altura, pero ajusta pesos con cuatro modos: promedio fijo, global por variable, hora×altura y régimen global por variable. No ajusta un tensor completo de régimen×hora×altura. Dos priors: igual por miembro o igual por familia (según args). Regímenes poco frecuentes (<12 horas evaluadas en ajuste) usan pesos globales. F2 fit, F1 select, reajuste F2+F1, F0 report. También registra F1/F0 fuerte-este. Comparaciones prefijadas: R6, R6+R8–13, R6+físicos, R6+destilados, R6+R7 si existen, R6+R14, R6+todos, R13 reproducido y ampliado, R14 solo, pool 13, reemplazo 1:1 destilados, compacto5. R6/R13 congelados se reportan con sus pesos archivados (F1 retrospectivo de pesos reajustados no equivale a score prospectivo de selección). Selección automática de candidato por F1 para inspección, no autorización de envío. F0 se computa después de fijar la elección. Híbrido conservador 50/50 con R6 prefijado. El comparador ignora controles R14 al construir pools de novedades.

La implementación de pesos R14 usa regularización distinta a R13; el R6 congelado es el punto de comparación exacto. No esperar que R6 reoptimizado replique exactamente el histórico. No se optimiza con datos del test, ni se usa el score público para elegir.

## Resultados y respaldo

Archivos en train/runs: `r14_pre_*`, `r14_final_*` inventory/candidates/selection/report/plan, `r14_individual.csv`, `r14_individual_summary.csv`, `r14_paired.csv`, `submission_r14_final_plan_selected.csv`, `submission_r14_final_plan_conservative.csv` si todos los full necesarios existen. `r14_paired.csv` compara cambios emparejados en F0/F1/F2 y media. `f2_fit` es ajuste, no validación independiente. `f1_like`/`f0_like` son subgrupos con el umbral R14; no sustituyen F1. Consultar registros de cada corrida si aparece ERROR. CSV de Kaggle se escribe según el orden de sample_submission, con 646800 filas y RH recortada.

No usar `git add .`. Guardar solo scripts/documentación y reportes/planes JSON pequeños. Pesos y predicciones deben seguir en respaldo privado, no en GitHub por defecto. Para respaldar los informes de R14, copiar a `docs/versiones/r14_checkpoint/` CSV (usar `git add -f` explícito para CSV de métricas) y JSON, **no submissions**. Registrar las comparaciones probadas y las hipótesis descartadas, no solo el ganador.

## Inferencia producto

Nuevos modelos por hora: `modelo_r14.Corrida14(carpeta).predecir(X,t)`; día conjunto: `modelo_r14_daily.CorridaDaily14`; CPU: `modelo_r14_cpu.CorridaCPU14`. Mantener contexto UTC completo, márgenes y mismos stats. El nuevo plan usa formato de pesos `(4 regímenes,8 horas,3 zonas,4 vars,K)`; `adaptativo_r14.combine` implementa mezcla. La app debe integrar un router de clases según args y utilizar exactamente pesos/miembros de una submission seleccionada y reproducible; no está integrada todavía.

## Verificaciones realizadas

En snapshot local de las ramas: compilación, dry-run de 228 y 306 tareas, test_r12 y test_r14 sobre terreno y meteorología sintéticos, una época completa CPU para matriz, FiLM/rotación, modelo diario y corrector local; paridad exacta de recarga en tres redes; disminución de la norma de divergencia discreta; comparación Gram vs RMSE directo; ensayo de pipeline de integración con dos pools y exportación sintética 646800 filas; importación sin sobrescribir con ZIP sintético y rechazo de conflicto. No hay resultados meteorológicos reales de R14, no se ha ejecutado en CUDA ni con los archivos oficiales de predicciones. Las pruebas son funcionales, no evidencia de mejora. No se ha enviado nada ni modificado GitHub.
