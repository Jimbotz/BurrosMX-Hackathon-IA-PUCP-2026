# BurrosMX — ronda 2

Extrae este ZIP en la raíz del proyecto, al lado de modelo.py. Solo agrega dos scripts a train/. Requiere el paquete de optimización nocturna ya instalado; no sustituye sus archivos ni los resultados existentes. No contiene datos oficiales ni pesos.

## Primero: evaluar ensambles de la ronda 1 sin entrenar

```powershell
python train/diagnostico_ensamble.py --export
```

Compara tres grupos de miembros con promedio uniforme y pesos convexos regularizados. Ajusta los pesos en fold 2, selecciona grupo y regularización por fold 1, vuelve a ajustar con ambos y reporta fold 0. Este último es exploratorio, no una validación ciega, porque ya se ha consultado en la ronda 1. Guarda `diagnostico_ensamble.csv`, `diagnostico_similitud_RH/T/U/V.csv` (similitud coseno de errores, no correlación Pearson) y `diagnostico_weights.json`. No utiliza el leaderboard ni necesita el dataset de test.

## Después: nuevos entrenamientos

```powershell
python train/ronda2.py --dry-run
python -u train/ronda2.py --hours 6 --batch 8 --cpu-threads 8 --gpu-threads 3
```

15 configuraciones nuevas x 3 folds = 45 corridas (39 GPU y 6 CPU). El presupuesto solo limita inicio de corridas. Se usa el mismo orquestador que ronda 1. Puedes repetir exactamente el comando para continuar; los nombres r2_* no colisionan con n_*. Si cambia batch u otra configuración, no reutilices el directorio de una corrida incompleta con argumentos distintos. El dry-run crea carpetas vacías de corrida, no entrena.

Al terminar:

```powershell
python train/resumen_noche.py
python train/diagnostico_ensamble.py --include-r2 --export
```

La opción `--include-r2` incorpora las configuraciones r2_* con los tres folds completos. Exporta al mismo archivo de diagnóstico, guarda una copia antes si quieres conservar la selección de ronda 1.

## Full y submission (solo después de revisar la selección)

```powershell
$pesos = Get-Content .\train\runs\diagnostico_weights.json -Raw | ConvertFrom-Json
$nombres = @($pesos.PSObject.Properties.Name | ForEach-Object { $_ -replace '^full_', '' })
python -u train/ronda2.py --mode full --names $nombres --hours 12 --batch 8 --cpu-threads 8 --gpu-threads 3
```

Comprueba que todos los miembros terminaron y tienen test_pred.npy. Para exportar con el generador original, conserva una copia de noche_weights.json si existe:

```powershell
if (Test-Path .\train\runs\noche_weights.json) { Copy-Item .\train\runs\noche_weights.json .\train\runs\noche_weights_backup.json -Force }
Copy-Item .\train\runs\diagnostico_weights.json .\train\runs\noche_weights.json -Force
python train/resumen_noche.py --submission
```

La salida es train/runs/submission_noche.csv. No se envía automáticamente a Kaggle. Conserva los pesos y configuración exactos para el producto y la reproducibilidad. Si se usaron argumentos de CPU o batch distintos durante CV, repítelos en full para mantener configuración equivalente.

## Verificación y límites

Se comprobó compilación, dry-run completo y cálculo de RMSE del ensamble contra cálculo directo con errores sintéticos. No se ha ejecutado entrenamiento ni diagnóstico sobre las predicciones reales: estas no venían en resultados_ronda1.zip. Las variantes son hipótesis y no mejoras garantizadas. Los lags positivos y medias centradas usan pronósticos GFS futuros disponibles como entradas, no WRF futuro; el producto debe obtener ese contexto y avisar de los límites de horizonte. No se emplean datos externos para Kaggle.
