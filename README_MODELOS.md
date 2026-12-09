# Pesos del modelo BurrosMX

[Descargar pesos y artefactos desde Google Drive](https://drive.google.com/drive/folders/1J-ZaxTfRw5kfb5IaJzakGTnBhKfQ2yWK?usp=sharing)

Modelo utilizado para la integración: INIT53 (0.52746 público). Segundo candidato seleccionado: SPLIT81 TU (0.52787 público).

Los cuatro archivos de pesos son `CHECKPOINTS_FUSION41.zip`, `CHECKPOINTS_R17_VERIFIED.zip`, `CHECKPOINTS_R30.zip` y `CHECKPOINTS_DATA01_DATA03.zip`. Extraer cada ZIP bajo un subdirectorio de `models/`, preservando los nombres de los runs. El código de R30 se incluye en el repositorio.

Consultar [README_ENTREGA.md](README_ENTREGA.md) para instalar dependencias, descargar los datos de Kaggle con acceso autorizado, generar activos y ejecutar el notebook `train/submission_notebook.ipynb`. Los archivos históricos no son entradas de pronóstico en vivo.

Estado: 214/214 dependencias localizadas, replay integral pendiente de revisión; reentrenamiento íntegro y ejecución en producto con GFS actual no certificados. Verificar permisos de descarga para el evaluador conforme a las bases.
