# Senda · Senderismo en Áncash

Aplicación web móvil de BurrosMX para elegir una caminata, revisar su mapa y comparar horarios con el pronóstico de montaña. Incluye Laguna 69, Laguna Churup, el mirador de Parón, Laguna Wilcacocha y el mirador Pastoruri.

## Ejecutar Senda

1. Crea un entorno con Python 3.11 o 3.12 e instala las dependencias.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Coloca el archivo oficial `static.npz` en `data/`. Para reproducir el ejemplo del 15 de julio de 2024, coloca también `test.npz` en la misma carpeta. Ambos vienen en los [datos de la competencia](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data). La rama incluye los siete checkpoints finales, su configuración y las estadísticas de inferencia bajo `models/senderismo/`.
3. Ejecuta `python app/senderismo.py` y abre `http://localhost:8000`. Desde un teléfono conectado a la misma red, abre `http://IP-DE-TU-EQUIPO:8000`. Para instalarla como PWA y conservar el catálogo y los mapas sin conexión, sírvela por HTTPS y abre la app una vez en línea.

La barra inferior da acceso a Inicio, Rutas, Planear, Ventanas, Explorador meteo, GFS vs. IA, Expediciones y Acerca del modelo. **Planear** abre el mapa regional en 3D. Puedes acercarte a un sendero, volver a toda la zona y consultar su perfil o pronóstico. **Combinar rutas** permite guardar varias caminatas como etapas o trazar una sola caminata al marcar puntos conectados de OpenStreetMap. Los traslados entre etapas quedan aparte. Churup y Wilcacocha disponen de dos trazados cartografiados entre los mismos puntos.

La línea de tiempo del Explorador recorre el pronóstico hora a hora. La vista GFS vs. IA usa mapas sincronizados con un deslizador. En el pronóstico de una ruta hay un informe imprimible con el perfil, las horas de paso y las condiciones por tramo. Puedes importar o exportar GPX para trasladar trazados entre aplicaciones y relojes compatibles.

**Ventanas** compara destinos distintos, cada uno a su mejor hora de salida disponible. **Planear** también compara variantes del mismo destino cuando existen. Las tarjetas indican temperatura mínima, viento máximo, duración, motivo de la diferencia y qué rutas ya no tienen horario. La primera inferencia en CPU tarda varios segundos. El servidor reutiliza los campos por hora entre rutas y conserva el GFS hasta dos horas. La vista regional general, los mapas topográficos locales y las etapas guardadas quedan disponibles sin conexión tras abrir la app por HTTPS. Para ver todo el detalle 3D hace falta conexión o haber visitado esas teselas.

### Cartografía y pronóstico

- Los trazados de ida se extrajeron de OpenStreetMap. La app usa el mismo trazado en sentido inverso para el regreso. El [catálogo geográfico](app/senderismo_web/rutas.json) conserva los identificadores de vías OSM y la URL de cada extracción. Se puede regenerar con `python app/extraer_mapas_senderismo.py --cache-dir /tmp/senda-datos`.
- El mapa regional usa una pirámide de teselas de [Sentinel-2](https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel2.html) y elevación [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM), servida desde `app/cartografia_senderismo/region.sqlite`. La cobertura aproximada es de 100 × 128 km. Para regenerarla, instala `rasterio` y ejecuta `python app/extraer_region_senderismo.py`. Los perfiles y los mapas topográficos locales conservan los [Terrain Tiles de Mapzen](https://registry.opendata.aws/terrain-tiles/). La página [Fuentes y créditos](app/senderismo_web/creditos.html) recoge las atribuciones y las escenas descargadas.
- Al acercarse a un destino, el mapa 3D superpone una imagen continua con bordes suaves sobre la cobertura regional. Las texturas se empaquetan con Android. Para regenerarlas, descarga `BAND0` de la [escena CBERS-4A de Pastoruri](https://data.inpe.br/bdc/stac/v1/collections/CB4A-WPM-L4-DN-1/items/CBERS_4A_WPM_20250507_245_126_L4) y ejecuta `python app/extraer_texturas_senderismo.py --pastoruri-pan <ruta-a-BAND0.tif>` con `rasterio` y Pillow.
- El ensamble usa siete redes de cinco familias. La entrada en vivo proviene de NOAA GFS vía Open-Meteo, muestreada en la grilla de 0,25° del reto y con el ajuste de altitud de Open-Meteo desactivado. La salida a 3 km se consulta en la celda más cercana a cada punto del sendero. El modo histórico ejecuta las mismas redes con la entrada GFS oficial de julio de 2024.
- La comparación de horarios considera la temperatura y el viento del trayecto. La cobertura es de 72 horas en hora de Perú. Las estimaciones de duración y las condiciones de acceso se deben revisar antes de salir.

### Comprobaciones

```bash
python app/test_riesgo.py
node --test app/test_plan_senderismo.mjs
curl -fsS 'http://localhost:8000/api/pronostico/laguna69?modo=historico'
```

## Hackathon IA PUCP 2026 · Repositorio base

**DSC PUCP × Grupo de Inteligencia Artificial PUCP (IA-PUCP)**

Convierte el pronóstico global del clima (GFS, ~27 km) en mapas de alta resolución (3 km) de humedad, temperatura y viento para la Cordillera Blanca, y llévalo a un producto que le sirva a alguien real.

> **Lleva tu modelo más allá de la métrica.**

Este repositorio es la **plantilla de tu equipo**: tiene la estructura, el starter del modelo y un ejemplo de producto que ya corre. Las reglas completas están en las **bases** y el detalle de cómo participar, en la **Guía del participante**. Si hay una contradicción, prevalecen las bases.

## 0. Crea el repositorio de tu equipo

1. Arriba a la derecha, haz clic en **Use this template → Create a new repository**.
2. Créalo en la cuenta de un integrante, **público**, con el nombre que quieran.
3. Agrega a los demás integrantes como colaboradores (*Settings → Collaborators*).
4. Clónalo y trabaja ahí. La URL de ese repositorio es tu entregable B.

## Estructura

```text
├── README.md               ← esta guía (reemplázala por la de tu producto al final)
├── REPORTE_PRODUCTO.md     ← reporte que completa tu equipo
├── requirements.txt
├── data/                   ← aquí bajas la data de Kaggle (no se sube a GitHub)
├── train/
│   └── starter_notebook.ipynb   ← de la data oficial al submission.csv (score ≈ 0.40)
├── models/                 ← pesos de tu modelo final
└── app/                    ← tu producto
    ├── gfs_forecast.py     ← descarga el pronóstico GFS en el formato de tu modelo
    └── ejemplo_producto.py ← ejemplo de punta a punta: GFS → modelo → alerta de heladas
```

## 1. Baja la data (desde Kaggle)

La data **no está en este repositorio** (pesa más de lo que GitHub acepta). Bájala desde la pestaña *Data* de la competencia o con la API de Kaggle, desde la raíz del repositorio:

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

| Archivo | Contenido |
|---|---|
| `train.npz` | `X` (2935, 17, 13, 4) GFS · `Y` (2935, 70, 35, 4) WRF · `times` — 18 feb a 30 jun 2024 |
| `test.npz` | `X` (792, 17, 13, 4) · `times` — 2 jul a 4 ago 2024 (sin `Y`: eso es lo que predices) |
| `static.npz` | `dem` (70, 35) en metros y las coordenadas de ambas grillas |
| `sample_submission.csv` | Formato de envío, lleno con la climatología (score 0) |

**Convenciones**

- Variables, en este orden: `RH` (%), `T` (K), `U` (m/s), `V` (m/s).
- GFS 17×13: **fila 0 = norte**. WRF y DEM 70×35: **fila 0 = sur**. Columna 0 = oeste en ambas.
- `times` en formato `YYYYMMDDHH` y en **UTC** (hora de Perú = UTC − 5).
- Valida con un corte temporal (por ejemplo, las últimas 2 semanas de junio). **Nunca** con un split aleatorio.

## 2. Entrena tu modelo (`train/`)

```bash
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook train/starter_notebook.ipynb
```

El starter carga la data de `data/`, valida con la métrica oficial, entrena una CNN chica con el relieve, genera `submission.csv` y guarda los pesos en `models/modelo.pt`. También corre en Kaggle (pestaña *Code* de la competencia, con *GPU T4*) o en Google Colab.

Úsalo como punto de partida: tu versión final debe quedar en `train/` como un **notebook reproducible** que, corrido de principio a fin solo con la data oficial, entrene tu modelo y genere el `submission.csv` de tu submission final.

## 3. Construye tu producto (`app/`)

Tu producto usa **el mismo modelo** con el que compites en Kaggle, alimentado con el pronóstico GFS de Open-Meteo. Alrededor puedes agregar lo que quieras: LLMs, traducción, alertas, otras fuentes de datos.

```python
from gfs_forecast import get_gfs_forecast, make_windows

X, times = get_gfs_forecast(forecast_hours=48, cache_path="gfs_cache.npz")
# X: (horas, 17, 13, 4) = RH (%), T (K), U, V (m/s) · times en UTC
Xw, tw = make_windows(X, times)   # (horas, 3, 17, 13, 4) = [t-2, t-1, t]
# normaliza igual que en tu entrenamiento y pásalo a tu modelo

# Fechas pasadas (opcional, solo para el producto):
Xp, tp = get_gfs_forecast(start_date="2026-07-01", end_date="2026-07-07")
```

Prueba el ejemplo de punta a punta (necesita `data/static.npz`):

```bash
python app/ejemplo_producto.py
```

Genera `app/salidas/alerta_heladas.png`. Luego reemplaza la función `predecir()` por tu modelo, cargando los pesos de `models/`, y construye tu producto sobre esa base (o reemplázalo por completo).

**Usa caché.** Cada descarga de la grilla completa cuenta como ~221 llamadas al plan gratis de Open-Meteo (5,000 por hora). Guarda el resultado y refréscalo cada 1 a 6 horas; no descargues en cada consulta del usuario.

**Regla de datos:** `gfs_forecast.py` es solo para el producto. Para entrenar y para la submission de Kaggle solo se puede usar la data oficial de la competencia.

### Producto BurrosMX: QuemaSegura (app web móvil)

Riesgo de incendio a 3 km y ventanas seguras para quemas agrícolas en el Callejón de Huaylas. Usa el GFS, un ensamble de 5 familias de redes (promedio simple) y el índice de Fosberg. La confianza sale del desacuerdo entre los modelos.

1. `pip install -r requirements.txt` y `data/static.npz` + `data/test.npz` de Kaggle (sección 1).
2. **Pesos:** descomprime `BurrosMX_R8_R13_pesos_resultados.zip` en la raíz. Deben quedar `train/runs/<miembro>/{model.pt,stats.npz,args.json}` para `full_r12_moe_unet_distill`, `full_r13_moe_unet_distill_s1`, `full_r13_moe_unet_distill_s2`, `full_r11_operator_distill`, `full_r11_dilated_distill`, `full_r11_pyramid_distill` y `full_r8_warp_oro`.
3. Corre `python app/quema_segura.py` y abre `http://localhost:8000`. En el celular (misma wifi), abre la IP que imprime; se puede "agregar a la pantalla de inicio".

| Comando | Qué hace |
|---|---|
| `python app/quema_segura.py --salidas 2024-07-15` | Solo las salidas: semáforo y ventanas por localidad en pantalla, y el JSON en `app/salidas/` |
| `python app/quema_segura.py --salidas vivo` | Lo mismo con el GFS actual (cache de 3 h en `app/gfs_cache.npz`; sin internet usa el último guardado y lo avisa) |
| `python app/quema_segura.py --calibrar` | Recalcula los terciles de confianza con julio de 2024 |
| `python app/test_riesgo.py` | Tests: FFWI, ventanas (segura, viento fuerte 4 h después, confianza baja) y orientación de la grilla |

Archivos: `app/riesgo.py` (índices y reglas, con umbrales **preliminares** en `CONFIG`), `app/quema_segura.py` (GFS → ensamble → salidas y servidor, solo stdlib) y `app/web/index.html` (la app, sin dependencias).

## 4. Lo que debe tener tu repositorio al entregar

- [ ] `README.md` reescrito para tu producto: qué hace y para quién, cómo instalarlo y ejecutarlo en pocos pasos, el link al video pitch y los integrantes del equipo.
- [ ] **Un notebook reproducible de entrenamiento** en `train/` que, corrido de principio a fin solo con la data oficial, entrene tu modelo y genere el `submission.csv` de tu submission final. Fija las semillas, usa rutas relativas y déjalo con las salidas guardadas. Debe poder correr en Kaggle o Colab. Con nombre `submission_notebook.ipynb`
- [ ] **Los pesos del modelo** en `models/`. Guarda solo los pesos, no el estado del optimizador. Si aun así pasan de 100 MB (el límite de GitHub), súbelos a Google Drive o Hugging Face, con acceso para cualquiera con el link, y pon el link en el README.
- [ ] El código del producto en `app/`, que carga **esos mismos pesos**.
- [ ] `requirements.txt` con las versiones de las librerías que usaste.
- [ ] Ninguna clave de API en el código: usa variables de entorno.
- [ ] `REPORTE_PRODUCTO.md` completo (ver abajo).

### El reporte del producto

Completa `REPORTE_PRODUCTO.md` respondiendo sus 6 preguntas, de forma breve:

1. ¿Qué modelo o arquitectura usaron?
2. ¿Para quién es y qué problema le resuelve?
3. ¿Cuál es la propuesta de valor del producto?
4. ¿Por qué tu producto es diferente a algo usual?
5. ¿Cómo usa el producto la salida de tu modelo?
6. Limitaciones y próximos pasos.

El jurado lo lee durante la preselección: es la forma más rápida de que entienda tu solución antes de ver el video.

## Fechas clave (hora de Lima)

| Hito | Fecha |
|---|---|
| Cierre de inscripciones | lun 7 dic, 23:59 |
| **Cierre de Kaggle y entregables** | **mar 8 dic, 23:59** |
| Anuncio de finalistas | jue 10 dic |
| Final presencial | sáb 12 dic, 2:00–5:00 p. m., auditorio de FACI (PUCP) |

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143

La data de esta competencia fue reprocesada para el reto: no compares tus resultados con las métricas del paper.

## Contacto

DSC PUCP · dsc.pucp@gmail.com · Daniel Malca, organizador · daniel.malca@pucp.edu.pe

Dudas sobre la data o las reglas: en el grupo de participantes.
