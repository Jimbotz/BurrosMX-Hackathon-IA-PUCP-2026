# INIT53 · correctores del modelo enviado a Kaggle

INIT53 obtuvo 0,52746 en el leaderboard público. Es la salida del ensamble neuronal FUSION41 más estos correctores congelados:

- **00 UTC:** mezcla local; T, U y V al 75 % y RH al 25 %.
- **Resto de horas:** corrección espectral del 5 % en U y V.

| Archivo | Qué es |
|---|---|
| `init53_inference.py` | `Corrector` del paquete de relevo. Única modificación: el parámetro `static=`, para leer `data/static.npz` (dataset oficial, no versionado) en vez de una copia. Verifica su SHA256. |
| `init53_local_full.npz`, `frequency47_full_model.npz` | Coeficientes congelados. Sus SHA256 están en los manifiestos y `Corrector` los verifica al cargar. |
| `init53_export_manifest.json`, `init52_export_manifest.json` | Procedencia, validación y hashes. INIT53 usa el modelo espectral de INIT52. |
| `archivo_15jul2024.npz` | Salida archivada de FUSION41 (`fusion41`) e INIT53 de referencia (`init53`), del 15 jul 2024 a las 00–21 UTC, cada 3 h. No incluye datos de la competencia: el GFS se lee de `data/test.npz`. |

`app/weather/init53.py` ejecuta los correctores en el servidor y sirve el resultado en `/api/meteo/grid?model=init53`. La prueba `app/tests/weather/test_init53.py` comprueba la paridad con la submission (error < 1e-7).

**Pendiente:** los checkpoints de FUSION41. Sin ellos no hay INIT53 en vivo, y el pronóstico en vivo sigue con el R13 provisional del registro. El manifiesto marca la receta como `EXPLORATORY_NOT_GATE_APPROVED`: ver `limitations`.
