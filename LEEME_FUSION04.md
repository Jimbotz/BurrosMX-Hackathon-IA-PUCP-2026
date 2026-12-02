# FUSION04 — Warp dual + MoE stweighted45

Requiere la rama ml/burrosmx-data03 y los artefactos R17, DATA01–04 y FUSION03 ya existentes. No cambia de rama, no modifica entrenadores anteriores ni sube archivos a Kaggle. El directorio train/runs sigue siendo compartido con el worktree original: no ejecutar dos colas simultáneamente.

Entrenamiento: `python train/fusion04.py --dry-run`, después `python -u train/fusion04.py`. Cuatro FULL (Warp dual s0/s1 y MoE stweighted45 s0/s1), mismas opciones que DATA03. El maestro FULL se obtiene de los argumentos del modelo R17 que ya funcionó. Se verifican los SHA-256 de los dos CSV FUSION03 y los archivos de los nuevos FULL. Si falla, revisar el console.log correspondiente y reejecutar el mismo comando, sin cambiar las opciones.

Exportación explícita: `python train/fusion04.py --submission`. Genera `train/runs/submission_burrosmx_fusion04a.csv` y `train/runs/submission_burrosmx_fusion04b.csv`. No usar los CSV sintéticos de prueba (no incluidos).

Recetas: A toma FUSION03A como referencia y aplica pesos 0.10, 0.20, 0.20, 0.35 por RH,T,U,V; B toma FUSION03B y aplica 0.10,0.35,0.20,0.35. RH/T/U se obtienen del promedio de las dos semillas Warp dual; V del promedio de MoE ponderado. Las otras fracciones proceden de la referencia. Nunca utilizar RH/T de MoE.

Selección: 200 mezclas univariables contra A/B; 3749 combinaciones conjuntas elegibles incluyendo duplicados entre límites 20% y 35%. Cribado restringido a las 8 mejores opciones por variable, hasta dos familias/modos nuevos, ponderaciones máximas de 35%. Selección por máximo de la menor mejora F1/F2 tardío, dentro de cada referencia, sin usar score público. F0 diagnóstico repetidamente consultado, no holdout independiente. El bootstrap por días no corrige selección múltiple ni dependencia entre días. Los CSV de reportes documentan la búsqueda.

Validación del programa: compilación, dry-run de cuatro tareas, dos pruebas FULL reducidas en CPU (72 horas train, 24 test, una época, ancho 16, maestro sintético para MoE, un SSL para Warp), y exportación sintética con los dos CSV reales FUSION03 y todos los IDs oficiales. Pendiente ejecución real CUDA con el maestro FULL y todos los datos. Estas pruebas no acreditan la calidad predictiva de los FULL.
