# BurrosMX — R15 (30 noviembre 2026)

Paquete incremental sobre `ml/burrosmx-r14` (último commit confirmado `d793270`). No sustituye archivos R14. Solo código; no incluye dataset, predicciones ni maestros. No ejecuta envíos a Kaggle.

## Hallazgos R14 y cambio de criterio

- 228 validaciones, 62 reentrenamientos finales y 108 combinaciones marginales. 25 mejoran F1, ninguna mejora F2 fit. Base 121: F1 0.4940688659, F0 0.4955507150. El pool de 183: F1 0.4940967235, F0 0.495095 (redondeado).
- F2 era el mismo conjunto para ajustar pesos del ensamble, por lo que el veto marginal anterior favorecía a la base. No equivale a demostrar ausencia de diversidad útil. Nuevo diagnóstico: F2 temprano (16–22 mayo) ajusta pesos, día 23 embargo, F2 tardío (24–31 mayo) evalúa; F2 completo ajusta pesos para F1. F0 no entra en la selección automática, se evalúa solo con el candidato fijo; los folds son históricos, no una nueva prueba ciega.
- `matrix_distill` 20% en viento: +0.000268 F1 y +0.000877 en F1 fuerte-del-este, -0.001695 F2 fit. `local_linear` 10% en viento: +0.000433 F1, -0.001414 F2 fit. No se ha confirmado mejora en Kaggle.
- U-Net destilada: 8/8 controles mejoran F1 y promedio. Priorizar diversidad del error, no fuerza individual. FiLM, Daily14, proyección física anterior y matriz simple: no repetir sin nueva hipótesis.

## R15: 48 configuraciones x 3 folds = 144 validaciones

Cuatro familias: MoE, operador, Warp, Dilated; dos semillas (0,1) por familia.

| Variante | Configs | Hipótesis |
|---|---:|---|
| ssl | 8 | 8 épocas previas de reconstrucción GFS enmascarado; transferir encoder |
| wind | 8 | pérdida de RH/T=0, U/V=1, especialización supervisada |
| wind_ssl | 8 | especialización + preentrenamiento |
| low | 8 | U-Net destilada con corrección del maestro de baja frecuencia (media móvil 9x9) |
| high | 8 | U-Net destilada con corrección complementaria de alta frecuencia |
| wind_unet | 8 | U-Net destilada, pérdida exclusiva de viento |

Las salidas RH/T de especialistas no están entrenadas: **no se utilizan en el ensamble**. `Corrida14` conserva el contrato; para el producto aplicar el plan de pesos por variable, no promediar todas las salidas. El score total de los especialistas no es comparable como predictor completo. `r15_paired.csv` incluye delta de viento y de viento en régimen fuerte-del-este.

SSL usa solo GFS de la partición de ajuste, sin etiquetas WRF en el objetivo, y conserva los flujos aleatorios supervisados. Máscaras por bloques espaciales y por tiempos ocultan todas las características de esas posiciones; se reconstruyen los cuatro canales físicos normalizados. Los pesos del encoder se transfieren y se descarta el decoder SSL. El normalizador y el modelo supervisado mantienen la receta de R14 (contexto GFS de ±15 h como máximo, purga 24 h, sin WRF de validación). SSL no es un modelo fundacional. Los controles existentes R14 evitan repetir entrenamientos; los dos controles destilados MoE R12/R13 provienen de otra GPU, por lo que su comparación es aproximada y deberá replicarse localmente si resulta prometedora.

Sea D=maestro−WRF. Baja frecuencia: target=WRF+0.7 LP(D). Alta: target=WRF+0.7 (D−LP(D)). LP es media móvil 9×9, no descomposición espectral ortogonal. La suma de las dos correcciones coincide con la destilación original. Maestro histórico por fold, no cross-fit. Los datos del test no participan en el ajuste.

## Ejecutar en PowerShell

En el repo, con `.venv` activo:

```
git status --short
git switch -c ml/burrosmx-r15
# Extraer el ZIP en raíz. Añadir solo los 7 archivos enumerados abajo.
python train/test_r15.py
python train/ronda15.py --dry-run --gpu-threads 4 --max-batch 8
```

Dry run 144 tareas. Prueba del selector usando solo predicciones existentes (CPU):

```
python -u train/adaptativo_r15.py --existing-only --threads 27
```

No vuelve a entrenar. Es independiente de R15 y escribe `r15_existing_*`. Si aparece plan, revisar el reporte antes de exportar opcionalmente:

```
python train/adaptativo_r14.py --submission train/runs/r15_existing_plan.json --threads 27
```

Lanzamiento de experimentos + selección + full + export:

```
python -u train/inicio_r15.py --hours-cv 48 --hours-full 24 --cpu-threads 27 --gpu-threads 4 --max-batch 8
```

GPU secuencial; CPU se utiliza en la optimización de ensambles. Si se quiere solapar la primera fase de CPU y GPU, abrir otra PowerShell, activar entorno, ejecutar `adaptativo_r15.py --existing-only --threads 24` y en la otra ejecutar `inicio_r15.py --cpu-threads 24 ...`; preferible contar con 18 GiB libres. No lanzar dos colas GPU simultáneamente. La cola reutiliza R14, permite reanudar épocas supervisadas y omite corridas DONE. Una interrupción durante SSL anterior al primer checkpoint obliga a repetir SSL. El presupuesto limita iniciar tareas; no es una duración garantizada. No cambiar batch/threads de una corrida parcial sin resolver el checkpoint incompatible.

## Selector y reporte

- Compara familias existentes R14, nuevas R15 (pool completo y por familia con dos semillas), mezclas 5/10/20% all/wind/thermo y grupos de 8 miembros escogidos por complementariedad residual exclusivamente en F2 temprano.
- Base fija de 121 miembros, optimización por hora-altura igual a R14. El candidato debe ganar al menos .0002 en F1 y >0 en F2 tardío. Se reporta F1_like, no se ajusta con datos del test. Los candidatos son exploratorios: comparación con F0 después de cerrar selección; no seleccionar retrospectivamente por F0.
- Genera `r15_meta_inventory.json`, `r15_meta_candidates.csv`, `r15_meta_selection.json`, `r15_meta_report.json`; si hay candidato, `r15_meta_plan.json` y, tras full exitoso, `submission_r15_meta_plan_selected.csv`. Si no hay candidato, no se genera plan nuevo ni se lanza reentrenamiento. Un CSV antiguo podría quedar en disco; revisar fecha y reporte actual.
- `r15_individual.csv`, `r15_paired.csv`: métricas por fold, RMSE, viento y régimen.
- Si se interrumpe, reejecutar con mismos argumentos. Si CV ya terminó: `python -u train/inicio_r15.py --skip-cv --hours-full 24 --cpu-threads 27 --gpu-threads 4 --max-batch 8`.
- Validar candidato completo contra sample submission y discutir con el equipo antes de enviar. Conservar R6/R13 actuales. Si F0 empeora, no promover sin nueva evidencia independiente.

## Pendientes (no implementados en esta fase)

1. Destilación cross-fit verdadera: generar predicciones OOF de maestros en bloques tempranos (abril, mayo) con purga; auditar cobertura y procedencia, usar WRF directo donde no exista maestro. No usar el maestro que vio el ejemplo para afirmar OOF. Comparar receta y cobertura con control.
2. Ampliación temporal de los folds del modelo base y evaluación anidada del ensamble. El corte de R15 evalúa el meta-modelo, no añade observaciones nuevas.
3. Corrector residual convolucional sobre una base congelada con suficientes días OOF; evitar entrenar sobre errores in-sample del ensamble.
4. Mantener producto reproducible con el mismo plan y pesos del envío final.

## Pruebas realizadas

Compilación, dry run 144 tareas, SSL sintético, identidad de bandas, gradientes de especialista, matemáticas Gram y mezcla, prueba sintética de entrenamiento e inferencia recargada en CPU (diferencia máxima 0), selector temporal con fixture sintético. No ejecutado con dataset oficial, RTX 4060, maestros reales o predicciones locales. Los resultados sintéticos no constituyen resultados de la competencia.

Archivos incrementales: `LEEME_RONDA15.md`, `train/r15_objectives.py`, `train/exp_r15.py`, `train/ronda15.py`, `train/adaptativo_r15.py`, `train/inicio_r15.py`, `train/test_r15.py`.
