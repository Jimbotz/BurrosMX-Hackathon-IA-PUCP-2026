# models/

Pesos, registro y manifiestos de los modelos que carga el producto (`app/senderismo.py` → `app/weather/`).

| Archivo | Qué es |
|---|---|
| `registry.json` | Lista de modelos y cuál está **activo**. |
| `senderismo/` | **R13 compacto**: 7 redes de 5 familias, 34 MB. Es el modelo **provisional** del pronóstico en vivo. |
| `init53/` | Correctores de **INIT53**, el modelo enviado a Kaggle, y su salida archivada del 15 jul 2024 ([detalle](init53/README.md)). |
| `templates/modelo_final.manifest.template.json` | Plantilla del manifiesto para el modelo final. |
| `validaciones/` | Informes de validación operativa que autorizan la activación. |

Se guardan solo los pesos (`state_dict`, cargable con `weights_only=True`), sin el estado del optimizador.

## Modelo final (pendiente)

Las bases (regla 7d) exigen que el producto use **el mismo modelo** de la submission final de Kaggle: **INIT53** = FUSION41 + los correctores de `init53/`. El R13 compacto no lo es. Los correctores ya están; faltan los checkpoints de FUSION41. La app no necesita cambios: el servicio carga el modelo marcado como activo en `registry.json`. Pasos para quien entrenó FUSION41 (detalle en [docs/MODEL_INTEGRATION.md](../docs/MODEL_INTEGRATION.md), §10 y §11):

1. **Pesos:** cópialos en `models/<id>/<miembro>/` (`model.pt`, `stats.npz`, `args.json` por miembro). Si pasan de 100 MB, súbelos a Google Drive o Hugging Face con acceso para cualquiera con el link, y pon el link aquí y en el README principal.
2. **Código de inferencia:** si el modelo usa clases nuevas (por ejemplo `modelo_r14.py`), trae solo esos archivos y no sobrescribas los módulos que usa el R13.
3. **Manifiesto:** copia la plantilla a `models/<id>/manifest.json` y rellénala con los sha256 de cada artefacto, el plan de combinación que usó la submission y el id de la submission en `kaggle.submission`. Los correctores de INIT53 se aplican sobre la salida de FUSION41 con `app/weather/init53.py`; la prueba `app/tests/weather/test_init53.py` comprueba la paridad con la submission.
4. **Registro:** agrégalo a `registry.json` y valida con `cd app && python -m weather.validar_modelo <id> --inferencia --salida informe.json`.
5. **Activación:** guarda el informe en `validaciones/` y activa con `python -m weather.activar <id>`. Para volver atrás: `python -m weather.activar --revertir`.
6. **Comprobación:** reinicia `python app/senderismo.py` y revisa en `/api/meteo/status` el `id`, el `model_version` y que `fallback.used` sea `false`.
7. **Documentación:** completa en el README y en `REPORTE_PRODUCTO.md` las filas marcadas «⏳ Pendiente»: modelo, scores y notebook. Sube también `train/submission_notebook.ipynb`.

Link a los checkpoints de FUSION41, solo si no están en esta carpeta: ⏳ pendiente.
