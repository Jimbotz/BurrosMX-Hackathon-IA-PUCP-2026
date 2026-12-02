# DATA03 — Ablaciones de normalización

Requiere la rama ml/burrosmx-data01 con el piloto DATA01 y sus artefactos locales, incluidos data01_individual.csv y los maestros de F1/F2. No modifica archivos DATA01/FUSION03, no entrena FULL ni genera submissions. Usar el directorio de modelado independiente de SAR.

Piloto: 9 variantes × 2 arquitecturas × 2 folds (F2, F1) × semilla 0 = 36 corridas nuevas. Control, spacetime y cycle se comparan con los resultados guardados de DATA01/DATA02, no se reentrenan. MoE conserva su objetivo U/V, maestro y ponderación de 45 días; Warp conserva sus 8 épocas SSL y cabezas multiescala. Todos usan la base de sesgo de 14 días.

| Modo | Representación |
|---|---|
| space | media/desviación por celda y característica |
| hour | media/desviación por hora UTC y característica, regularizada hacia global |
| st15, st30, st60 | estadísticas espacio-temporales sobre las últimas 15, 30, 60 jornadas de calendario del fit |
| stweighted45 | momentos ponderados por recencia (vida media 45 días, mínimo relativo .25, normalización media 1) |
| strobust | mediana y IQR/1.349, cuantiles regularizados hacia climatología espacial |
| dual | concatenación de canales normalizados globalmente y espacio-temporalmente |
| stcycle | normalización espacio-temporal con slots restringidos al ciclo diario |

El suavizado por hora utiliza 8 observaciones equivalentes; el suelo de desviación es 0.1 de la desviación global. Los modos recientes usan el último timestamp de fit, no la fecha de validación. `dual` cambia el número de canales y la inicialización del encoder; SSL reconstruye los primeros cuatro canales globalmente normalizados, por lo que no es una ablación pura de estadísticos. `stcycle` conserva la media móvil GFS diaria de DATA01. No se ajustan estadísticas con validación/test. El contexto GFS disponible incluye lags futuros conforme al protocolo de DATA01. La prueba de invariancia opera sobre características ya calculadas; no es una prueba de todo el pipeline frente a cambios arbitrarios de entradas GFS.

Ejecutar en PowerShell desde C:\Proyectos\BurrosMX-ML con `$python` definido:

```
& $python train/test_data03.py
& $python train/ronda_data03.py --dry-run
& $python -u train/ronda_data03.py --bs 8 --threads 4 --min-ram 6 --hours 24
```

Resultados: `train/runs/data03_individual.csv`, `train/runs/data03_paired.csv`. Esta última tabla incluye la columna baseline (control, spacetime, cycle); no mezclar esos grupos al calcular medias. Reutiliza el umbral de R14 para régimen tipo test. Comparar score por máscara: U/V para MoE, todas para Warp. Los controles se leen de los reportes existentes; conservar el CSV original de 52 corridas. Confirmación posterior: `--families`, `--modes`, `--seeds 0 1`, `--folds 2 1 0` solo para candidatos seleccionados. No ejecutar otra cola GPU simultáneamente. Los nombres y argumentos de runs son fijos; si se cambia el código/hiperparámetros, usar nombres nuevos.

Pruebas realizadas en CPU: sintaxis, dry-run de 36 tareas, invariancia de estadísticas a cambios fuera del fit sobre dataset real, 18 forward/backward de redes reducidas, SSL en Warp, dos entrenamientos reducidos (72 horas fit, 24 val, una época, ancho 16, maestro sintético igual a WRF para MoE), guardado de predicciones/stats/pesos/DONE. Pendiente: CUDA, ejecución completa, métricas reales, integración de ensemble, confirmación temporal. No incluye PCGrad, fine-tuning ni cambios de intensidad de destilación; se reservan para una campaña posterior.
