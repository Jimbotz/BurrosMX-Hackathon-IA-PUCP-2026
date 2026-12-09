# models/

Pesos, registro y manifiestos de los modelos que carga el producto (`app/senderismo.py` → `app/weather/`).

| Archivo | Qué es |
|---|---|
| `registry.json` | Lista de modelos y cuál está **activo** (`init53`; `anterior`: `r13`). |
| `fusion41/`, `r17/`, `r30/`, `data01_data03/` | Pesos de **INIT53** (214 redes, 2,2 GB, fuera de git): se descargan del [Drive del equipo](https://drive.google.com/drive/folders/1J-ZaxTfRw5kfb5IaJzakGTnBhKfQ2yWK). El motor los busca por nombre en todo `models/` y verifica cada sha256. |
| `senderismo/` | **R13 compacto**: 7 redes de 5 familias, 34 MB. Fue el modelo provisional; queda como `anterior` para `--revertir`. |
| `init53/` | Correctores de **INIT53**, el modelo enviado a Kaggle, y su salida archivada del 15 jul 2024 ([detalle](init53/README.md)). |
| `templates/modelo_final.manifest.template.json` | Plantilla del manifiesto para el modelo final. |
| `validaciones/` | Informes de validación operativa que autorizan la activación. |

Se guardan solo los pesos (`state_dict`, cargable con `weights_only=True`), sin el estado del optimizador.

## Modelo activo: INIT53

INIT53 (0,52746 público) es el modelo enviado a Kaggle, como exige la regla 7d. `app/weather/init53_vivo.py` (clase `motor_init53` del registro) lo ejecuta con el motor de la entrega del equipo, `train/reproducibility/fusion41_engine.py`, sobre el GFS actual:

1. **Pesos:** extrae los cuatro `CHECKPOINTS_*.zip` del Drive en carpetas de `models/`. Genera los activos (`--freeze-only`, ver README principal) y comprueba que el preflight encuentre 214 de 214.
2. **Identidad:** `model_version` (`init53-<huella>`) cubre el código del motor, los sha256 de los 214 miembros, los activos, `static.npz` y la interpolación horaria.
3. **Validación:** `validaciones/init53-ed9ac1922efa.json` (`weather.validar_modelo init53 --inferencia`). Paridad con la submission en CPU sobre el 15 jul 2024: error máximo RH 0,006 %, T 0,0008 K, U/V 0,0014 m/s.
4. **Horas:** el motor pronostica solo las horas que evalúa Kaggle (00, 03, …, 21 UTC). Las intermedias se interpolan linealmente: capa del producto, no evaluada.
5. **Volver al R13:** `cd app && python -m weather.activar --revertir`, o `ANDESGUARD_MODEL=r13` sin tocar el registro.
