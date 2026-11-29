# BurrosMX — R5

Extrae este ZIP en la raíz del mismo proyecto con R1–R4 ya instaladas. No reemplaza archivos originales ni borra train/runs. Se necesita `.venv` con los requisitos anteriores y los cuatro archivos oficiales en `data/`.

```powershell
python train/ronda5.py --dry-run
python -u train/inicio_r5.py --hours-cv 6 --hours-full 3 --max-batch 8 --cpu-threads 6 --gpu-threads 3
```

14 configuraciones, 42 corridas de CV: 8 grafos dinámicos/híbridos y 6 especialistas horarios U-Net/ConvLSTM. Las colas tienen presupuesto para iniciar corridas, no duración mínima. El corrector CPU corre en paralelo y no está limitado por ese presupuesto. La selección y exportación también requieren tiempo adicional. No se envía nada a Kaggle. El corrector utiliza base fija OOF de R4 y selecciona alpha/modelo por variable en fold 1, con alpha=0 disponible. R5 no incluye corrector CNN ni optimización por régimen meteorológico; se posponen para no introducir demasiados cambios simultáneos.

El grafo aprende pesos de aristas dependientes del estado latente y el campo base normalizado; su orientación usa U/V normalizados, no un vector físico exacto. Las redes especialistas ponderan más las horas objetivo, siguen prediciendo todas las horas y conservan todas las muestras. Se mantienen SWA y protocolo forward. `adaptativo_r5.py` usa Gram de errores, F2 ajuste, F1 selección y reajusta F2+F1; F0 exploratorio. Compara pools R3, R4, R4+grafo, R4+horario, todos y compacto. `R4_frozen` es el ensamble R4 original, no se reajusta. El compacto es un subconjunto basado en F2, sin garantía de tamaño fijo ni de equivalencia a la mejor submission. La selección Gram no recorta RH; el reporte F0 usa recorte exacto. No elegir por leaderboard repetidamente.

## Reanudar
Ejecutar exactamente el mismo comando; las corridas DONE se omiten y el entrenamiento neuronal recupera checkpoints compatibles. Si un checkpoint incompatible aparece, conservarlo en otra carpeta antes de modificar argumentos. Si alguna corrida no acaba, se informa; solo se consideran configuraciones de 3 folds completos. Si faltan miembros full, el automatizador termina con error explícito antes de exportar. Puede usarse `--skip-cv` si la validación ya terminó. `--skip-corrector` permite prescindir del corrector independiente. `corrector_r5/DONE` y el CSV deben existir para omitirlo.

## Archivos
- `train/runs/r5_final_report.csv`: comparación de pools, F1 y F0.
- `train/runs/r5_final_candidates.csv`: estrategias y pesos de regularización evaluadas.
- `train/runs/r5_final_plan.json`: plan seleccionado por F1, y compacto.
- `train/runs/submission_r5_final_plan_selected.csv` y `submission_r5_final_plan_compact.csv`: candidatos, se validan antes de finalizar.
- `train/runs/corrector_r5/{report.csv,candidates.csv,plan.json}` y `submission_r5_corrector.csv`: corrector independiente, no parte del plan adaptativo.
- `train/runs/r5_corrector.log`: código de salida y progreso del corrector; no se usa Start-Process.
- `train/runs/resumen_noche.csv`: métricas individuales acumuladas.

`ensemble_r5.predecir(X,t,st,plan,raiz,candidate='selected',device=None,bs=8,threads=4)` carga miembros secuencialmente desde `raiz` (normalmente `train/runs` durante desarrollo). Esta ruta de inferencia cubre arquitecturas previas y R5, no el corrector independiente. Para entrega final verificar paridad sobre los datos reales y desplegar exactamente el candidato seleccionado. Conservar R4 como respaldo.

Pruebas en el entorno de desarrollo: compilación, dry-run 42 comandos, forward/backward dinámico/híbrido/U-Net y entrenamiento corto CPU sintético con recarga de modelo dinámico, prueba de alphas y Gram. No probados CUDA/Windows ni dataset oficial. No hay garantía de mejora. El presupuesto temporal no evita el uso de RAM elevado durante una corrida; empezar con batch 8, vigilar temperaturas y memoria. No eliminar modelos o CSV previos.
