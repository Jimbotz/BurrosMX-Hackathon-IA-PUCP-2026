# BurrosMX — entrega técnica consolidada

Hackathon IA PUCP 2026 | INIT53 (score público 0.52746) y SPLIT81 TU (0.52787). Este paquete sustituye los parches técnicos anteriores. No reemplaza el README de la aplicación, el reporte del producto ni el video del equipo.

**Carpeta de pesos y archivos de soporte del equipo:** [Google Drive](https://drive.google.com/drive/folders/1J-ZaxTfRw5kfb5IaJzakGTnBhKfQ2yWK?usp=sharing).

Actualización: el preflight local del 8 de diciembre de 2026 encontró 214/214 dependencias sin incidencias; se verificaron los 24 hashes de los ocho miembros DATA01/DATA03 y los 12 hashes de las fuentes R30. El resultado del replay integral aún no se ha recibido. Los permisos del Drive no se han verificado.

## 1. Qué incorporar en `main`

Extraer este ZIP en la raíz del repositorio, sin borrar la aplicación ni sus dependencias. Conservar `train/submission_notebook.ipynb`, `train/reproducibility/`, `evidence/`, `tools/` y este README. Añadir al README principal un enlace a este documento, los enlaces públicos autorizados de los pesos y las instrucciones de instalación. No incluir credenciales, archivos `.env`, datasets oficiales ni grandes ZIP en el historial Git. Las evidencias históricas son diagnósticos, no pronósticos de producción.

## 2. Instalación de los pesos y los datos

Descargar los paquetes de pesos del [Drive del equipo](https://drive.google.com/drive/folders/1J-ZaxTfRw5kfb5IaJzakGTnBhKfQ2yWK?usp=sharing): `CHECKPOINTS_FUSION41.zip`, `CHECKPOINTS_R17_VERIFIED.zip`, `CHECKPOINTS_R30.zip`, `CHECKPOINTS_DATA01_DATA03.zip` (ya generado). Extraer cada uno bajo un subdirectorio de `models/` manteniendo los nombres originales de cada ejecución. Las fuentes exactas de R30 ya están incluidas en esta actualización; no es necesario extraer otro parche. `R30_SOURCES_VERIFIED.zip` puede conservarse como respaldo. Verificar accesibilidad de los archivos a evaluadores; si las reglas requieren pesos en el repositorio, usar el mecanismo autorizado por la organización (p. ej., LFS o releases si lo permiten).

Obtener `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` desde el dataset oficial Kaggle, con una cuenta autorizada. Ubicar en `data/`. Extraer `BURROSMX_REPRO_INPUTS_INTERNAL.zip` en `repro_inputs/` si su acceso está autorizado. Sus predicciones históricas solo se usan para refit y comparación del notebook, nunca como entradas del motor de inferencia. No publicar datos de la competencia sin autorización. Si se necesita acceso de evaluadores a los artefactos internos, facilitarlo conforme a las reglas.

Instalar `train/reproducibility/requirements-neural.txt` en un entorno compatible con PyTorch 2.7.1 y CUDA (los pesos originales se ejecutaron con 2.7.1+cu126). No reemplazar innecesariamente una instalación CUDA que ya funciona. Python 3.11 o posterior.

## 3. Preparación en la computadora original (Windows)

Desde PowerShell ejecutar `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\run_final.ps1` en la raíz de este paquete extraído. Utiliza las rutas locales ya establecidas de BurrosMX y no utiliza AWS ni consume submissions. Comprueba ZIP y pesos por hash, recupera los ocho modelos DATA01/DATA03 de los runs locales, recupera fuentes R30 por hash y calcula los activos analógicos y temporales desde train oficial. A continuación ejecuta la inferencia histórica con todos los pesos, compara las salidas y guarda el reporte. El proceso se detiene explícitamente ante una dependencia ausente, incompatibilidad o discrepancia. Requiere espacio para extraer los pesos y CUDA. Para solo preparar los activos y los paquetes, añadir `-PrepareOnly` (no ejecuta la prueba integral).

La salida queda en `C:\Proyectos\BurrosMX-ML\ENTREGA_FINAL_VALIDACION`: `CHECKPOINTS_DATA01_DATA03.zip`, `R30_SOURCES_VERIFIED.zip`, `preflight.json`, `assets/` y, si se ejecutó la inferencia, `replay/full_replay_report.json`. Los nuevos ZIP deben compartirse con el equipo. Los ocho modelos adicionales no tienen hash original histórico de referencia disponible; la paridad de su salida debe comprobarse. El reporte final distingue una coincidencia dentro de tolerancia diagnóstica de una discrepancia. No es una prueba de identidad bit a bit.

## 4. Evaluación / notebook

Abrir `train/submission_notebook.ipynb` desde el repositorio y ejecutar sus celdas. Las secciones de entrenamiento intensivo e inferencia integral tienen banderas explícitas; activar `BURROSMX_RUN_FULL_REPLAY=1` para esta última. Las rutas por defecto se pueden ajustar con `BURROSMX_DATA`, `BURROSMX_INTERNAL`, `BURROSMX_WEIGHTS`, `BURROSMX_ASSETS`, `BURROSMX_OUT` y `BURROSMX_DEVICE`.

Para generar activos desde el train oficial y verificar directamente el modelo con los pesos ya instalados (desde raíz del repositorio):

```bash
python train/reproducibility/fusion41_engine.py --freeze-only --data data --assets model_assets
python train/reproducibility/fusion41_engine.py --weights models --assets model_assets --data data --references repro_inputs --output repro_output/full_replay --device cuda
```

El motor utiliza GFS original y pesos, no las predicciones históricas. Se calculan FUSION41, INIT53 y SPLIT81 TU; los CSV archivados se usan únicamente para comparación posterior. El umbral diagnóstico exige RMS normalizado ≤ 0.002 en cada variable y máximo absoluto ≤ [0.05, 0.03, 0.03, 0.03]. Revisar el JSON y no declarar paridad si el resultado no la confirma. Las pruebas de refit de correctores no necesitan la GPU. El notebook incorpora comandos de reentrenamiento NIGHT38, FUSION11/12 y NIGHT09, pero no acredita el reentrenamiento completo desde cero de los 214 miembros.

## 5. Integración en la aplicación

Conectar la obtención GFS actual del producto al motor. Añadir `train/reproducibility` a la ruta de importación de Python. Instanciar una vez por proceso:

```python
from fusion41_engine import FusionEngine
engine = FusionEngine(weights="models", assets="model_assets", device="cuda")
pred = engine.predict(X_hourly, times_hourly, times_eval, version="init53")
```

Entrada `X_hourly`: (N,17,13,4), orden RH (%), T (K), U/V (m/s), coordenadas GFS oficiales, timestamps UTC `YYYYMMDDHH`, orden cronológico, contexto horario incluyendo 00 UTC y los lags anteriores y posteriores de los modelos. `times_eval` selecciona horas múltiplos de 3 presentes en la entrada. Salida `(len(times_eval),70,35,4)`, orden RH,T,U,V. `version="split81_tu"` aplica la variante más reciente. El servicio debe propagar errores en lugar de presentar pronósticos archivados como actuales. No se ha verificado la adquisición Open-Meteo de la aplicación ni el tiempo de respuesta del grafo completo. Mostrar incertidumbre y no garantizar seguridad de rutas.

## 6. Estado de evidencia

- R17: 135 configuraciones recuperadas con hashes originales; replay histórico anterior con diferencias pequeñas CPU/GPU.
- R30: replay histórico separado; las 12 fuentes exactas ya se incluyen en este paquete, con sus hashes verificados.
- NIGHT38 local_seed: 264 mapas, diferencias absolutas cero, pesos y normalizadores verificados.
- INIT53 y SPLIT81: refit y paridad desde FUSION41 archivado verificados.
- Nuevo grafo: prueba sintética de 15 etapas, 214 dependencias; entrenamiento analógico y normalización temporal comprobados con datos oficiales. No se ejecutó el grafo completo con los 214 checkpoints originales en el entorno de preparación; no se afirma paridad completa ni reentrenamiento de todos los miembros.

La entrega técnica solo puede considerarse integralmente verificada después de revisar el reporte de la prueba con los pesos originales y comprobar el funcionamiento del producto con GFS actual. El preflight no acredita paridad de inferencia. Consultar las bases para confirmar los requisitos de entrega y acceso.
