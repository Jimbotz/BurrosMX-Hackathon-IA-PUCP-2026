# BurrosMX R7 — exploración y continuidad de R6

Extraer en la raíz del repositorio, sobre la rama `ml/burrosmx-r6`. Requiere los scripts de R1–R6, sus resultados locales, el dataset oficial y el entorno Python actual. No se requieren bibliotecas nuevas si scikit-learn, joblib, scipy, psutil y torch están disponibles. No se utilizan predicciones del compañero.

## Ejecutar

```powershell
python train/ronda7.py --dry-run --cpu-threads 27 --cpu-workers 3 --gpu-threads 4 --max-batch 8
python -u train/inicio_r7.py --hours-cv 48 --hours-full 24 --cpu-threads 27 --gpu-threads 4 --cpu-workers 3 --max-batch 8
```

78 corridas de validación (54 GPU, 24 CPU); una GPU y hasta tres procesos CPU con nueve hilos cada uno. 26 configuraciones. Los límites de tiempo se aplican al inicio de las tareas, no fuerzan 72 horas de cómputo ni cancelan una tarea que ya empezó. El umbral de 6 GiB libres antes de lanzar procesos es preventivo, no un límite de consumo. Se recomienda 18 GiB libres, almacenamiento suficiente y ventilación. Si falta RAM, usar dos workers y 26 hilos totales. No cambiar opciones de una corrida GPU interrumpida si existe resume.ckpt: reanudar con los mismos argumentos.

## Familias
- Axial: atención por filas y columnas en la malla reducida.
- Filtros dinámicos: 9 pesos normalizados por celda aplicados a los vecinos latentes.
- Estado diagonal temporal: recurrencia con decaimiento aprendido y compuertas, no es Mamba ni pronóstico causal estricto (la media GFS diaria usa horas futuras disponibles).
- Haar: subbandas de baja y alta frecuencia sobre mapas latentes; reconstrucción mediante cabeza aprendida, no una DWT completa con inversa exacta.
- MoE variable-specific: cuatro expertos, compuertas por celda y variable; híbrido operator+MoE.
- Continuidad de MoE, warping y operadores: ancho, ponderación de variables y rango.
- CPU: modos EOF/PCA de residuos normalizados por variable; regresión PLS, ExtraTrees, random Fourier features con Ridge, y boosting histograma sobre los coeficientes. Los transformadores y modelos se ajustan solo con el periodo de entrenamiento de cada fold. El estado se guarda en eof_state.joblib; cargar únicamente archivos locales de confianza.

## Evaluación
F2 ajusta pesos, F1 selecciona, F2+F1 reajusta, F0 es diagnóstico exploratorio; no constituye una prueba nueva e independiente. Compara grupos R6 congelado, R6 reoptimizado, R6+arquitecturas, R6+continuidad, R6+CPU, R6+R7 y R7 solo. No se sube nada a Kaggle automáticamente. Mantener intactas las submissions R4/R6. El script guarda dos CSV: selected y conservative (50/50 con R6), planes y reportes con prefijo R7. La selección usa F1, no F0 ni el leaderboard.

## Respaldo
```powershell
python train/respaldo_r7.py --tag r7_checkpoint
git add docs/versiones/r7_checkpoint
git commit -m "Resultados experimentales R7"
git push
```
No subir datos, predicciones masivas, credenciales ni el entorno virtual. Los pesos y los estados se conservan localmente. Integración en producto todavía pendiente. Pruebas de CPU sintéticas, no validación real en CUDA/Windows.
