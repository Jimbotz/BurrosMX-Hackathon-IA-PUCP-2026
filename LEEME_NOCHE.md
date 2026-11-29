# BurrosMX · Experimentos nocturnos (overlay)

Extrae **el contenido** de este ZIP en la raíz del repositorio BurrosMX, al lado de `modelo.py`. No reemplaza archivos originales. No contiene datos oficiales ni pesos. Trabaja con una copia o rama independiente.

## Inicio (Windows PowerShell)

Con el entorno Python del equipo activado (Python 3.11 recomendado, PyTorch >=2.4 con CUDA si hay GPU NVIDIA):

```powershell
python -m pip install -r requirements.txt -r requirements-noche.txt
nvidia-smi
python train/preflight_noche.py
python train/noche.py --dry-run
python -u train/noche.py --hours 10 --batch 8 --cpu-threads 8 | Tee-Object -FilePath train/runs/noche_global.log -Append
```

También puedes ejecutar `powershell -ExecutionPolicy Bypass -File .\INICIO_NOCHE.ps1 -Horas 10` (usa `.venv` si existe; bypass solo en ese proceso). No requiere administrador. Si CUDA no está disponible, el orquestador omite la GPU y corre los modelos CPU. Instala una distribución PyTorch CUDA compatible con tu driver desde https://pytorch.org/get-started/locally/; no desinstales un entorno que ya funciona. `--batch 8` es conservador, no garantiza memoria suficiente. Si falla por OOM, usa un nombre nuevo o renombra únicamente la carpeta incompleta de la corrida antes de cambiar el batch. Para iniciar solo CPU: `python -u train/noche.py --hours 10 --cpu-only`. Para GPU: `--gpu-only`.

Se requieren `data/train.npz`, `data/test.npz`, `data/static.npz`, `data/sample_submission.csv` de Kaggle. La cola no descarga ni sube nada. No compartas los datos, predicciones ni checkpoints intermedios públicamente. No ejecutes varias colas a la vez sobre las mismas carpetas. Reserva al menos 15–25 GB libres en disco, idealmente más si corres todos los modelos. Deja el PC conectado y sin suspensión. El límite de horas es **blando**: no se lanzan tareas nuevas después del plazo, pero una tarea en curso termina. Se ejecuta un proceso CPU y uno GPU a la vez; los fallos se registran y no detienen el resto de la cola. Si cierras el proceso, reinicia exactamente con los mismos argumentos; los modelos completados se omiten, las redes reanudan desde la última época guardada, y LightGBM desde la última variable completada (la variable interrumpida se reentrena). No se implementó reanudación dentro de una época o árbol. No edites datos/configuración entre reanudaciones. Los cambios de configuración requieren nombres nuevos o mover la carpeta anterior.

## Diseño de la evaluación

- Folds 2,1,0: 16–31 mayo, 1–15 junio, 16–30 junio respectivamente. Entrenamiento exclusivamente anterior al inicio de cada fold, con purga 24 h. El `fold 0` original es comparable en cuanto a la máscara de entrenamiento, aunque la selección del ensamble previo ya lo usó.
- `val_pred.npy` guarda todas las horas de validación, `val_times.npy` guarda su orden. El score nuevo utiliza exclusivamente horas UTC múltiplos de 3, RMSE por variable y denominadores fijos oficiales. No equivale a un score Kaggle real, por diferencias de distribución.
- Todos los modelos usan exclusivamente los datos oficiales. La entrada incluye GFS de horas posteriores a t en varias configuraciones; son pronósticos de entrada, no WRF futuro. Confirmar que el producto disponga de todo ese contexto y no mezcle indebidamente ciclos de pronóstico.
- Ridge aprende un mapa residual multisalida con PCA del GFS, interacciones horarias y regularización. LightGBM usa una muestra aleatoria de píxeles, variables locales y regionales, DEM, sesgo de los 30 días recientes y 4 regresores independientes. No son modelos por celda individual.
- La red ConvLSTM procesa secuencias de GFS en grilla gruesa; la variante de ventanas desplazadas usa atención local con padding/máscara, inspirada en Swin, no reproduce TAUT ni Swin completo. Las variantes de pérdida y climatología son hipótesis. Todos los modelos de redes conservan SWA.
- Se recomienda comparar `n_ref96` (normalización de la pérdida por climatología train), `n_metric96` (denominadores oficiales), `n_convlstm`, `n_window`, `n_climwind`, `n_recent14` y semilla alternativa. El batch nuevo es distinto al del compañero; no es réplica exacta.

## Resultados de mañana

```powershell
python train/resumen_noche.py
```

Ver `train/runs/resumen_noche.csv` y `train/runs/<nombre>_f<fold>/console.log`. Los resultados incompletos no deben considerarse candidatos finales. Los nombres de las corridas antiguas sin `val_times.npy` se aceptan solo en fold 0, suponiendo el orden original. Para comparar ensambles de forma justa, pide al compañero `train/runs/` (predicciones, configs y pesos) por un canal privado del equipo.

Elige modelos utilizando primero folds 1 y 2. Por ejemplo, **solo si están completos en los tres folds**:

```powershell
python train/resumen_noche.py --blend n_ridge n_boost n_metric96
```

Ajusta pesos convexos y regularizados por variable en folds 1/2; informa fold 0 y promedio uniforme. Evita probar muchas combinaciones mirando fold 0. El script también estima cuantiles residuales empíricos por hora y variable y evalúa cobertura marginal en fold 0; no son probabilidades de heladas calibradas, ni intervalos simultáneos por mapa. El ajuste de pesos y cuantiles comparte folds 1/2; para calibración formal reservar periodos separados y evaluar cobertura por elevación/régimen. No usar la dispersión de 18 modelos como incertidumbre total sin calibración.

Si los modelos nuevos mejoran y deseas generar una submission:

```powershell
python -u train/noche.py --mode full --names n_ridge n_boost n_metric96 --hours 24 --batch 8 --cpu-threads 8
python train/resumen_noche.py --submission
```

Usa exactamente los mismos nombres e hiperparámetros de tu selección (ejemplo anterior). El CSV se guarda en `train/runs/submission_noche.csv`. El runner no sube a Kaggle. No es necesario esperar a todos los demás candidatos si la selección está lista. Si quieres ahorrar GPU, puedes seleccionar solo CPU. Verifica la cantidad oficial de filas (646800) y que no haya NaN. El manifiesto de pesos está en `train/runs/noche_weights.json`.

## Aprovechar el ensamble de 18 modelos

Con las predicciones originales de fold 0 y full copiadas a `train/runs/` en sus directorios originales, y un manifiesto nuevo (`noche_weights.json`):

```powershell
python train/mezclar_actual.py --alpha 0.2
```

Compara ensamble viejo, nuevo y mezcla fija 80%/20%. Si faltan archivos, muestra error con la ruta faltante. La mezcla es exploratoria porque el ensamble anterior ya fue ajustado usando fold 0. No uses resultados públicos para ajustar decenas de pesos. Una vez entrenados todos los modelos nuevos y antiguos sobre train completo, si decides usar la mezcla:

```powershell
python train/mezclar_actual.py --alpha 0.2 --submission
```

Genera `submission_hibrida.csv` y `hibrido_weights.json`. Se puede pasar 4 alphas en orden RH T U V, definidos antes de evaluar. El código no necesita los WRF del test. Conserva una segunda submission de respaldo.

## Inferencia de producto

```python
from ensemble_noche import predecir_ensamble
# X: (N,17,13,4), t: YYYYMMDDHH UTC, st: static oficial disponible legítimamente
P = predecir_ensamble(X, t, st, 'train/runs/noche_weights.json', 'train/runs', device='cpu')
```

El adaptador carga redes o modelos CPU secuencialmente. Para distribución final, empaquetar solo artefactos permitidos, `args.json`, `stats.npz`, `model.pt` para redes o `boost_0.txt` a `boost_3.txt` para boosting; incluir `modelo.py`, `modelo_noche.py`, `ensemble_noche.py`, `train/cpu_noche.py` y dependencias. `stats.npz` contiene parámetros aprendidos, no muestras completas. El uso/redistribución del DEM oficial debe ajustarse a la regla de datos: no publicar `static.npz` sin autorización, preguntar a organizadores cómo entregar los estáticos para el producto. El modelo final debe corresponder al de Kaggle. Comparar inferencia de producto contra CSV con tolerancia numérica antes de entregar.

## Qué se verificó

Se ejecutaron pruebas de forward/backward CPU con datos sintéticos para U-Net original, cross-attention, ConvLSTM y atención por ventanas. También se completaron pruebas sintéticas de entrenamiento ridge, LightGBM, una red ConvLSTM de una época, tres folds, ajuste de ensamble, cuantiles, generación de CSV e inferencia mixta. No se ejecutaron con dataset real, CUDA ni Windows en este entorno; no se midió tiempo real ni mejora de score. Los experimentos son candidatos, no un modelo ganador garantizado. El archivo PS1 no fue ejecutado aquí. Los datos sintéticos no se incluyen en el paquete.
