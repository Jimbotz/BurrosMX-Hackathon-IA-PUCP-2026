# DATA01 — Piloto de ingeniería de datos BurrosMX

Base: rama ml/burrosmx-r17 (25cd57d). FUSION02 (0.51205 público) es la referencia del equipo; esta campaña CV no modifica su receta. No reemplaza código ni artefactos anteriores. No abre test.npz, no entrena full, no genera ni sube submissions.

## Diseño

7 representaciones × 2 familias × 1 semilla (0) × 2 folds (F2/F1) = 28 corridas, 4 controles y 24 modificaciones. Purga 24 h, SWA fijo. MoE destilado U/V con recencia 45 días de R17; Warp con ScaleHeads de R30 y 8 épocas SSL, pérdida multiescala .2, 45 épocas supervisadas. Batch 8 para ambas familias en RTX 4060; R30 original usó 16. Se entrenan controles locales y no se reclama reproducción exacta del checkpoint de AWS. La comparación principal de MoE es U/V; la de Warp es RH/T/U/V. No se usa la puntuación pública para elegir mezclas.

| Modo | Cambio |
|---|---|
| control | Interpolación existente + sesgo 14 días por hora/celda; normalización global |
| ridge30 | Ridge por hora/celda sobre Y-interp(X), cinco características regionales (media RH/T/U/V y magnitud del viento medio), últimos 30 días fit, penalización 8 en unidades de suma de cuadrados, intercepto no penalizado |
| ridgeall | Igual, con todo fit |
| regime30 | Sesgo por hora/celda, seis regímenes (tercil velocidad × signo U); contracción 8 observaciones hacia media horaria de fit reciente |
| spacetime | Normalización de entradas GFS por hora/celda, momentos contraídos hacia climatología por celda (8 observaciones), suelo de escala 0.1 del global |
| cycle | Los slots relativos no cruzan 00 UTC; faltantes sustituidos por instante central; las 00 UTC faltantes usan primera hora del día como en control. El canal de media móvil ±12 h se conserva, así que NO es un bloqueo de todo contexto entre ciclos |
| maskdiff | Indicador de presencia por slot y 4 diferencias normalizadas respecto al instante central, cero para slots faltantes; aumenta 5 canales por slot |

Todas las estadísticas y etiquetas utilizadas en la base se ajustan solo con fit. SSL usa GFS de fit. El contexto GFS de validación conserva el protocolo de disponibilidad de pronósticos de las rondas anteriores. Los targets de destilación deben provenir del maestro del fold (el entrenador heredado comprueba cobertura y ausencia de valores fuera de fit). La base es ajustada in-sample en fit, no cross-fitted; evaluar después si conviene cross-fitting. Estas recetas nuevas no reproducen necesariamente la auditoría estadística previa bit a bit. DATA01_auditoria_bases.csv contiene los resultados de la implementación entregada, 4 métodos × 7 folds.

## Arranque en C:\Proyectos\BurrosMX-ML

```powershell
$python = "C:\Users\guill\OneDrive\Documentos\PERU\BurrosMX-Hackathon-IA-PUCP-2026\.venv\Scripts\python.exe"
& $python train/test_data01.py
& $python train/ronda_data01.py --dry-run
& $python -u train/ronda_data01.py --bs 8 --threads 4 --min-ram 6 --hours 24
```

No ejecutar junto con otra cola de modelado. Se detiene ante el primer fallo, conserva checkpoints R17, omite corridas completas y se reanuda con el mismo comando. `--hours` limita el inicio de nuevas tareas, no mata una corrida activa. No cambies batch/hilos al reanudar con los mismos nombres. Los logs están en train/runs/data01_*/console.log. Desde otra terminal en el worktree ML: `& $python train/ronda_data01.py --resumen`. Comparte data01_individual.csv y data01_paired.csv de train/runs. No mezclar artefactos de compañeros ni hacer commits de train/runs o data.

Pruebas locales: compilación, dry run 28, datos reales de entrenamiento y static, invariancia al modificar etiquetas fuera de fit, 14 forwards/backwards en CPU, SSL, dos smoke de extremo a extremo (72 horas reales, 1 época, ancho 16; maestro de prueba construido con Y fit para verificar interfaz, no un resultado científico). No se ejecutaron las 28 corridas CUDA. No hay soporte de inferencia de producto/full para estas nuevas stats hasta revisar resultados. Las próximas rondas de confirmación y selección contra FUSION02 quedan por definir a partir del piloto.
