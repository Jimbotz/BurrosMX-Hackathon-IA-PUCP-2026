# R17 — Robustez meteorológica (fase local independiente de P17A/B/C)

Base congelada: receta R16 de 129 miembros, score público 0.51040, F1 0.4963465303, F2 tardío 0.5182603138, F0 0.4962994529. No elegir por Kaggle. No usar GFS de test para ajuste. No se incluye el dataset ni los pesos.

## Diseño
32 configuraciones, 96 validaciones: MoE/Warp/Operator, 2 semillas, variantes destiladas de viento con (a) balance fijo de cuatro regímenes, (b) decaimiento temporal de 45 días, (c) pérdida de magnitud del viento con coeficiente 0.2, (d) balance + magnitud. MoE y Warp no destilados añaden balance y magnitud (8 configs). Los controles son los correspondientes `r15_*_wind_unet_s*` y `r15_*_wind_s*`, sin repetirlos. Las cuatro entradas se conservan; únicamente U y V pueden entrar al ensamble.

- Balance: velocidad del viento medio GFS en el recorte central [6:11,4:9]; tercil superior ajustado solo con train; cuatro regímenes por signo U y velocidad. Pesos suavizados hacia frecuencia uniforme, limitados antes de normalizar. No es Group DRO; tampoco es la ponderación hacia la distribución reciente de R9.
- Recencia: semivida 45 días, piso 0.25 antes de normalizar. No elimina observaciones antiguas. El entrenador mantiene la normalización de pesos por lote de R16.
- Magnitud: RMSE de diferencia de magnitudes sqrt(U^2+V^2+eps) en m/s, normalizado por la media de las referencias oficiales U/V, añadido con coeficiente 0.2 a la pérdida por componentes. Usa el mismo objetivo (destilado o WRF real) que el control. No es recalibración posterior.

## Requisitos y comandos (desde raíz, venv activo)
Requiere código y artefactos previos R14–R16, incluyendo el parche `io_retry_r16.py`, los maestros originales y predicciones de R16 y sus integrantes. No reemplaza archivos anteriores.

```
python train/test_r17.py
python train/ronda17.py --dry-run --cpu-threads 24 --gpu-threads 4 --max-batch 8
python -u train/inicio_r17.py --hours-cv 24 --cpu-threads 24 --gpu-threads 4 --max-batch 8
```

La cola se reanuda con el mismo comando. `--hours-cv` limita el lanzamiento de nuevas corridas; no mata procesos en curso. `--skip-cv` solo si las 96 validaciones están completas. Se registra `r17_timing.json`. No reentrena ni exporta automáticamente: devuelve reportes y un plan si supera el filtro. Se conserva R16 si no hay promoción.

## Selección
Mismo protocolo que R16, reconstruyendo su receta por variable en cada periodo y verificando paridad de F1, F2 tardío, F1 tipo test y F0 (diagnóstico). F2 temprano -> F2 tardío; F2 entero -> F1. Selección por F1, mejora mínima .0002, F2 tardío positiva, delta tipo test >= -.0003. Una receta conjunta disjunta U/V adicional. F0 se calcula para el candidato seleccionado tras fijar la receta. Los folds han sido consultados antes; sigue siendo exploratorio. No consulta el test para seleccionar. Se incluyen únicamente los nuevos modelos R17 en las mezclas candidatas; las ramas P17 se integrarán después de auditar sus resultados.

Reportes: `r17_individual.csv`, `r17_paired.csv`, `r17_meta_candidates.csv`, `r17_meta_inventory.json`, `r17_meta_selection.json`, `r17_meta_report.json`, `r17_timing.json`, y `r17_meta_plan.json` si hay candidato. Cada corrida contiene `robustness.json` con sus parámetros efectivos de ponderación.

Tras revisar el plan, si se aprueba y todos los integrantes anteriores están disponibles, se puede entrenar y exportar:

```
python -u train/ronda17.py --mode full --plan train/runs/r17_meta_plan.json --hours 24 --cpu-threads 24 --gpu-threads 4 --max-batch 8
python train/adaptativo_r14.py --submission train/runs/r17_meta_plan.json --threads 24
```

Verificar que `Pendientes: 0`, que cada miembro del plan tiene DONE y test_pred.npy, y que el CSV coincide con sample_submission antes de enviar. Nunca enviar automáticamente.

## Pruebas
Compilación, dry-run de 96 tareas con repositorio reconstruido, pruebas sintéticas de pesos train-only, gradientes de magnitud (incluido viento cero), igualdad de opciones de control y máscaras de mezcla. Sin prueba con datos oficiales o CUDA en este entorno. Los criterios y coeficientes son hipótesis, no resultados.
