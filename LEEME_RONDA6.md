# BurrosMX — Ronda 6

Paquete incremental. Extraer en la raíz del proyecto, junto a `modelo.py`. Requiere R1–R5, datos oficiales locales y entorno `.venv` anterior. No borra ni modifica archivos existentes. R4 (0.50468 público) sigue siendo el campeón confirmado. No utiliza predicciones del compañero; cinco configuraciones reproducen ideas de su informe, no el ensamble exacto de 18 modelos.

## Ejecución

```powershell
python train/ronda6.py --dry-run
python -u train/inicio_r6.py --hours-cv 24 --hours-full 12 --cpu-threads 0 --gpu-threads 4 --cpu-workers 2 --max-batch 8
```

33 configuraciones, 99 validaciones (69 GPU, 30 CPU). Dos procesos CPU y uno GPU como máximo. `--cpu-threads 0` calcula el presupuesto como hilos lógicos menos cuatro auxiliares GPU y dos de reserva; divide entre workers. No garantiza 100% de CPU ni RAM máxima; espera si hay menos de 6 GiB antes de iniciar otro proceso. Los límites se aplican al inicio de corridas, no detienen procesos activos ni incluyen necesariamente la selección. Puede finalizar antes. Si el portátil se calienta excesivamente o se vuelve inestable, reducir hilos/workers. Mantener el batch 8. Reiniciar con parámetros idénticos para conservar checkpoints. Si la validación ya acabó, usar `--skip-cv` con los demás parámetros iguales. No ejecutar dos orquestadores a la vez. La nueva ronda solo genera CSV si están todos los integrantes requeridos.

## Familias

- `operator*`: operador de bajo rango tipo branch/trunk más corrección espacial local (inspirado en DeepONet; no implementación de un paper).
- `day*`: Transformer que analiza los ocho pronósticos GFS de las horas 00,03,...21 UTC del mismo día y la hora objetivo; máscara explícita de entradas faltantes. Requiere el pronóstico del día completo para reproducir inferencia, no observaciones WRF.
- `warp*`: desplazamientos aprendidos de las características interpoladas; no solver atmosférico ni integración semi-Lagrangiana física.
- `moe*`: mezcla de cuatro expertos espaciales con dilataciones diferentes y pesos por celda.
- `pyramid*`: procesamiento multiescala con pirámide de pooling y fusión.
- `dilated*`: red de dilataciones multiescala sin U-Net.
- `kernel*`: kernel ridge multisalida sobre campos de residuos con PCA y fase horaria periódica.
- `analog*`: vecinos históricos ponderados para residuos del GFS interpolado; no reutiliza predicciones ajenas.
- Cinco corridas de referencia tipo Cross-attention/atención temporal con denominadores oficiales durante el entrenamiento y semillas nuevas.

## Resultados

`train/runs/r6_final_report.csv`, `r6_final_candidates.csv`, `r6_final_plan.json`, `submission_r6_final_plan_selected.csv`, `submission_r6_final_plan_conservative.csv`. Selección F2 ajuste, F1 selección, F1+F2 reajuste, F0 diagnóstico exploratorio. Comparaciones con R4/R5 congelados; híbrido fijo 50/50 R4/R6. No se ajusta nada contra Kaggle. No sube submissions automáticamente.

## Respaldo Git

Antes de entrenar, `python train/respaldo_r6.py --tag r5_checkpoint` exporta metadatos y huellas SHA256 de submissions a `docs/versiones/r5_checkpoint/`. No incluye predicciones ni pesos ni datos. Comprueba que `git status` funciona y que `git remote -v` apunta al repo de tu equipo. Si descargaste un ZIP sin `.git`, clona el repo en otra carpeta y copia los scripts; no inicialices un repositorio independiente sin verificar el remoto. En el repo correcto, crea una rama con `git switch -c ml/burrosmx-r6` (si existe, `git switch ml/burrosmx-r6`). Añade solo código y metadatos:

```powershell
git add -- .gitignore ':(glob)modelo*.py' ':(glob)ensemble*.py' ':(glob)train/*.py' ':(glob)LEEME*.md' ':(glob)INICIO*.ps1' docs/versiones/r5_checkpoint
git diff --cached --stat
git diff --cached --name-only
```

Inspecciona todo lo staged antes de `git commit -m "Checkpoint R5 y exploracion R6"` y `git push -u origin ml/burrosmx-r6`. No ejecutar `git add .` ni forzar archivos ignorados. Mantén `data/`, `train/runs/`, `.venv/`, credenciales, matrices de predicciones y checkpoints fuera de Git. Guarda `train/runs` en almacenamiento privado/local aparte si quieres proteger pesos y predicciones (Git solo protege lo añadido). El estado kernel contiene información derivada de datos de entrenamiento; no publicarlo sin comprobar las reglas de distribución. Al finalizar: `python train/respaldo_r6.py --tag r6_checkpoint`, añade únicamente esa carpeta y código modificado, commit y push. No hay push automático.

## Pruebas / límites

Compilación, dry-run, forward/backward de seis familias GPU en CPU, ajuste y predicción kernel y análogos sintéticos, una corrida sintética completa del Transformer diario y una de kernel en fold 2, compatibilidad de ambas predicciones con `load_fold`. No se probó el conjunto oficial, CUDA, el orquestador completo en Windows ni la latencia de producto. Integración de inferencia para producto pendiente: `modelo_r6.build` y `normalized_context`, `modelo_r6_cpu.predict` permiten reconstruir modelos a partir de los archivos guardados; el adaptador de aplicación debe invocarlos y probar equivalencia. F0 ha sido consultado reiteradamente. No hay garantía de mejora.
