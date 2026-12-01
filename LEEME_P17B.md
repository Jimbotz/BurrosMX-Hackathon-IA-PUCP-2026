# P17B · Aprendizaje multitarea

P17B mide si reducir el conflicto entre RH, T, U y V mejora MoE y Warp con la validación temporal de R16. Cada corrida se ejecuta con una GPU y guarda las predicciones y marcas de tiempo de todas las horas del fold.

## Ejecutar

Con el conjunto oficial en `data/` y un entorno Python con PyTorch CUDA, NumPy, pandas, SciPy, scikit-learn, threadpoolctl y psutil:

```bash
python train/test_p17b.py
python train/ronda_p17b.py study --dry-run
python -u train/ronda_p17b.py pilot --hours 2
python -u train/ronda_p17b.py study --hours 10
python -u train/ronda_p17b.py followup --hours 1
python train/ronda_p17b.py report
```

El piloto y el estudio comparten configuración y nombres. Repetir el mismo comando reanuda desde el último checkpoint. Mantener `--batch`, `--epochs` y el resto de los argumentos al reanudar. En AWS, `train/aws_p17b_worker.sh` ejecuta el estudio y sincroniza artefactos a una ruta S3 privada. El apagado al terminar se activa con `P17B_AWS_STOP=1` en una instancia dedicada.

## Diseño

- Diagnóstico de normas, cosenos y proporción de conflictos del encoder compartido en dos lotes por época.
- Controles con la pérdida normalizada de R16 y las mismas semillas, optimizador, épocas, lote y SWA que sus variantes.
- PCGrad sobre los parámetros compartidos. Los decodificadores y el resto de la red conservan el gradiente de la función de pérdida de cada variante.
- Decodificadores termodinámica/viento con un control de capacidad equivalente, cuatro decodificadores y compuertas por variable.
- GradNorm, incertidumbre homoscedástica, alternancia de objetivos, PCGrad con dos decodificadores y PCGrad con destilación. El maestro de cada fold promedia los controles MoE y Warp entrenados en ese fold y solo proporciona objetivos dentro de su partición de entrenamiento. Es una comparación emparejada con maestro dentro de muestra.
- Operator y Warp con U-Net convnext como pruebas de transferencia.
- F2 y F1 como ventanas de evaluación exploratoria. Cada ajuste utiliza observaciones de antes de su fold con una separación de 24 horas. La cola fija la selección de las variantes primarias en F1 antes de ejecutar el diagnóstico F0.
- Métrica Kaggle cada tres horas UTC y cortes por régimen usando el tercil superior de velocidad GFS calculado en el entrenamiento de F2. El criterio combinado usa viento fuerte con componente U negativa en la región central.

El seguimiento vuelve a comparar MoE con destilación y Warp con incertidumbre con dos semillas. La comprobación exige deltas F1 positivos en ambas semillas y delta medio positivo en F2 antes de calcular el diagnóstico F0.

## Salida

Cada carpeta `train/runs/p17b_*_fN/` guarda `args.json`, `result.json`, `model.pt`, `stats.npz`, `val_pred.npy`, `val_times.npy`, diagnósticos por época y `DONE`. Las predicciones conservan el orden RH, T, U, V y la forma `(N,70,35,4)`. La inferencia de estos pesos usa `CorridaP17B` en `modelo_p17b.py`.

En `train/runs/p17b_reports/` están `individual.csv`, `paired.csv`, `gradient_diagnostics.csv`, `ensemble_candidates.csv` y, tras la selección, `selection.json`. Las mezclas se comparan con los controles en las mismas horas. La cola usa los datos oficiales de entrenamiento y evaluación local.
