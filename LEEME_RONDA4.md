# BurrosMX R4 — arquitecturas diferentes y stacking

Extraer en la raíz de BurrosMX después de R3, sin sustituir ni borrar los resultados. Requiere las dependencias previas. Desde PowerShell en la raíz:

```powershell
.\.venv\Scripts\Activate.ps1
python train/ronda4.py --dry-run
powershell -ExecutionPolicy Bypass -File .\INICIO_RONDA4.ps1 -HorasCV 6 -HorasFull 3 -MaxBatch 8 -CpuThreads 6
```

36 validaciones nuevas: FNO (FFT en float32 y padding), GNN con aristas topográficas fijas, híbridos, cabezas por grupo horario, recurrencia y semillas. Todas usan el preprocesamiento y protocolo forward anteriores; SWA desde época 10 de 20. Las cabezas horarias comparten backbone. Los pesos de aristas dependen de distancia y diferencias de elevación; no es GraphCast ni un simulador físico. FNO no reproduce exactamente ningún paper. El corrector CPU usa LightGBM sobre el error de un promedio fijo de 14 modelos existentes, con dispersión, GFS, relieve y hora. Ajusta F2, selecciona F1, reajusta F2+F1; F0 exploratorio. No usa el R3 optimizado sobre esos mismos folds como entrada de entrenamiento. Selección de los 14 basada en resultados anteriores: no independiente. Si alpha=0, se seleccionó no corregir; no enviar automáticamente.

Monitoreo CPU: `Get-Content train/runs/r4_corrector_stdout.log -Wait -Tail 20`. GPU: `Get-Content train/runs/r4_fno32_f2/console.log -Wait -Tail 20`, `nvidia-smi -l 5`. No cerrar consola principal. Verificar temperatura CPU y GPU. Al menos 15 GiB disponibles al comienzo; el orquestador espera si menos de 4 GiB libres al lanzar una corrida; no limita picos durante entrenamientos. Si falla VRAM, usar batch 4 y mover solo el directorio incompleto con checkpoint de configuración anterior; no modificar corridas completas. Para reanudar, repetir el comando con los mismos parámetros; usar `-SinCorrector` si ya terminó el corrector (no se reanuda a mitad de fit). Presupuestos de colas no son tiempos mínimos ni máximos estrictos del proceso completo. El corrector puede prolongar la ejecución.

Resultados: `train/runs/r4_final_report.csv`, `r4_final_candidates.csv`, `r4_final_plan.json`, `resumen_noche.csv`, `corrector_r4/report.csv`, `corrector_r4/candidates.csv`, `corrector_r4/plan.json`, `submission_r4_final_plan_adaptive.csv`, `submission_r4_final_plan_global.csv`, `submission_r4_corrector.csv`. Los dos primeros CSV de submission solo aparecen si todos los miembros requeridos tienen predicciones completas. Comparar con R3_original. No usar F0 como prueba ciega ni inferir leaderboard. Mantener R3 0.50303 como respaldo. Para producto, las redes nuevas se cargan con `modelo_r4.Corrida`; el corrector requiere sus modelos LightGBM y el mismo promedio fijo y cálculo de features (ver script); integrar y probar antes de seleccionar una submission definitiva. El ensamblador previo no reconoce R4 por defecto.

Pruebas efectuadas: compilación, forward/backward CPU en dimensiones reales con datos sintéticos, 36 comandos dry-run, LightGBM sintético con extracción de features y predicción. No entrenado con dataset real ni verificado CUDA/PowerShell en Windows. Si algún experimento falla, revisar console.log y DONE. No se realiza envío a Kaggle.
