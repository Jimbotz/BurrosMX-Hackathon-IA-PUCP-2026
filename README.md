# AndesGuard AI · BurrosMX

**Hackathon IA PUCP 2026.** Nuestro modelo convierte el pronóstico GFS (~27 km) en mapas de 3 km de temperatura, humedad y viento para la Cordillera Blanca. AndesGuard AI lleva esos mapas a dos usuarios concretos:

- **Senda, para senderistas:** elige la caminata y la hora de salida con menos frío y viento en cada tramo del sendero. También indica cómo llegar, calcula «tu día» completo y acompaña la caminata con GPS, aviso de desvío y SOS.
- **AndesSAR, para rescatistas:** recibe los SOS en tiempo real con el pronóstico del modelo en el lugar. También muestra las excursiones que no volvieron a tiempo, y permite organizar misiones y analizar el clima por sector de búsqueda.

El valor depende del modelo. Con solo el GFS, una celda de 27 km mezcla valles y cumbres. En los 7 días que revisamos (4 del pronóstico del 8 de diciembre de 2026 y 3 del histórico de julio de 2024), el ranking con solo GFS eligió siempre el Mirador de Parón. El modelo de 3 km distingue la altura de cada tramo: en Parón estima en promedio 8 °C menos que el GFS y lo dejó último o penúltimo esos 7 días. La app muestra siempre las dos fuentes lado a lado.

| | |
|---|---|
| **Video pitch** | ⏳ Pendiente |
| **Reporte del producto** | [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) |
| **Producto** | Se ejecuta en local (ver abajo) |
| **Integrantes** | Jayme Said Barbosa Hernandez · Guillermo Carreto Sánchez · Aishlinn Ivette Samperio Ortiz · Samuel Soriano Chavez |

> **⏳ Pendiente: los checkpoints de FUSION41.** El modelo enviado a Kaggle es **INIT53** (0,52746 en el leaderboard público): el ensamble FUSION41 más unos correctores. Los correctores ya están en [`models/init53/`](models/init53/README.md), y el comparador de la app ya muestra INIT53 con el histórico del 15 de julio de 2024. Faltan los checkpoints de FUSION41 para correrlo en vivo. Mientras tanto, el pronóstico en vivo usa el **R13 compacto**, un modelo provisional que no es el de Kaggle (`models/senderismo/`). Las bases (7d) exigen que el producto use el mismo modelo de la submission. Quien desarrolló FUSION41 solo tiene que seguir [models/README.md](models/README.md#modelo-final-pendiente). La app no necesita otros cambios.

## Ejecutar en local

Requisitos: Python 3.11 a 3.13 y unos 2 GB libres (PyTorch).

1. Clona el repositorio e instala las dependencias:

   ```bash
   git clone https://github.com/Jimbotz/BurrosMX-Hackathon-IA-PUCP-2026.git
   cd BurrosMX-Hackathon-IA-PUCP-2026
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Descarga `static.npz` desde los [datos de la competencia](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data) y colócalo en `data/`. Para el ejemplo histórico del 15 de julio de 2024, agrega también `test.npz`.
3. Arranca el servidor y abre http://localhost:8000:

   ```bash
   python app/senderismo.py
   ```

   La primera consulta descarga el GFS actual de Open-Meteo y corre el modelo en CPU. Tarda unos 30 s; después, el servidor reutiliza el resultado y renueva el GFS cada 2 h.

Desde un teléfono en la misma red, abre `http://IP-DE-TU-EQUIPO:8000`. Para instalarla como app (PWA) y usar los mapas sin conexión, sírvela por HTTPS.

**Cuentas, grupos y SOS (opcional).** Usan Supabase. Copia `app/senderismo_web/services/config.example.mjs` a `config.mjs` con la URL y la clave pública (*publishable*) de tu proyecto, y aplica las migraciones de `supabase/migrations/`. El rol de rescatista solo se asigna desde Supabase; un usuario no puede dárselo a sí mismo. Detalles en [docs/GPS_BACKEND.md](docs/GPS_BACKEND.md). Sin `config.mjs`, todo lo demás funciona.

**¿El servidor dice que el modelo no se puede activar?** Pasa en copias de Windows descargadas antes de `.gitattributes`: Git convirtió los saltos de línea y la huella del modelo ya no coincide. Vuelve a sacar esos archivos (en Git Bash):

```bash
rm $(git ls-files models 'modelo*.py') && git checkout -- models 'modelo*.py'
```

## Qué hace la app

Se entra con una sola cuenta (correo o Google) que sirve para los dos perfiles: senderista o rescatista.

**Senda (`#inicio`)**
- **Inicio:** la mejor salida de hoy según el modelo y la que elegirías solo con GFS.
- **Ventanas:** compara los destinos, cada uno a su mejor hora. La tarjeta «Lo que GFS no ve» muestra cuándo el modelo cambia la decisión.
- **Ficha de ruta:**
  - mapa 3D y perfil;
  - «Cómo llegar y tu día»: transporte desde Huaraz o desde tu ubicación, ritmo y horario completo;
  - «Planear con el clima»: temperatura y viento por tramo a la hora de paso, con el modelo y GFS lado a lado.
- **Planear:** centrado en el mapa, con carreteras desde Huaraz y tramos a pie hasta cada inicio.
- **Clima:** modelo y GFS por hora sobre el mapa, y la serie de 48 h en el punto que toques.
- **Seguir (`#seguimiento/<ruta>`):**
  - aviso de desvío y detección del sendero por el que va cada persona;
  - grupo en tiempo real y SOS;
  - el GPS sigue grabando al cambiar de pestaña;
  - al iniciar, deja un plan de salida con la vuelta prevista, que AndesSAR usa para detectar excursiones vencidas.
- **Comparador:** GFS y modelo lado a lado, incluido INIT53, el modelo de Kaggle, con el histórico del 15 de julio de 2024.
- **Más:** Explorador meteo, Combinar rutas, GPX y «Nuestro modelo y los datos».

**AndesSAR (`#sar`)**
- **SOS recibidos:**
  - llegan en tiempo real con el pronóstico del modelo en el lugar, la ruta real y la ficha de la persona;
  - las excursiones vencidas aparecen aunque el teléfono ya no tenga señal.
- **Misiones:** se comparten entre rescatistas, quedan ligadas al SOS y a la ruta, y tienen persona buscada y rescatista a cargo.
- **Mapa operativo:** área y sectores de búsqueda.
- **Análisis meteorológico:** capas del modelo y de GFS, y diferencia modelo − GFS por sector.
- **Ventanas operativas:** horas en que un equipo puede operar según sus límites.
- **Informes:** exportación en JSON y GeoJSON.

## De dónde sale el pronóstico

1. **Entrada:** el servidor descarga el GFS de NOAA vía Open-Meteo en la grilla de 0,25° del reto (17 × 13 celdas). Usa la configuración por defecto de Open-Meteo, que reproduce el GFS oficial del reto. Guarda el resultado en caché y lo renueva cada 2 h.
2. **Modelo:** el modelo activo de `models/registry.json` produce la grilla de 3 km (70 × 35 celdas) de las 4 variables. Antes de activarse, cada modelo se valida contra su manifiesto con sha256: `docs/MODEL_INTEGRATION.md`.
3. **Uso:** cada punto del sendero toma su celda de 3 km a la hora en que pasarías por ahí. Así se ordenan salidas y destinos, y se arma el pronóstico del SOS.
4. **Modo histórico:** corre el mismo modelo con el GFS oficial de julio de 2024 (`data/test.npz`).

API: `GET /api/pronostico/<ruta>?modo=vivo|historico` y `GET /api/meteo/status`. Ver [docs/WEATHER_API.md](docs/WEATHER_API.md).

### Cartografía

- Los trazados se extrajeron de OpenStreetMap. El [catálogo](app/senderismo_web/rutas.json) conserva los identificadores de vías OSM; se regenera con `python app/extraer_mapas_senderismo.py`.
- **Mapa regional:** Sentinel-2 y Copernicus DEM GLO-30, en `app/cartografia_senderismo/region.sqlite`. Se regenera con `python app/extraer_region_senderismo.py`, que necesita `rasterio`.
- **Texturas 3D:** se regeneran con `python app/extraer_texturas_senderismo.py`.
- **Atribuciones:** la página [Fuentes y créditos](app/senderismo_web/creditos.html) recoge las atribuciones y escenas.

## Modelo y entrenamiento

| | |
|---|---|
| Modelo del producto hoy | R13 compacto: 7 redes de 5 familias (U-Net destilada con 3 semillas, operador, dilated, pyramid, warp + orografía). Se combinan con el promedio de las familias. 34 MB en `models/senderismo/`. |
| Modelo de Kaggle | **INIT53**, 0,52746 en el leaderboard público: FUSION41 más correctores. Correctores en `models/init53/`; ⏳ faltan los checkpoints de FUSION41 |
| Notebook de la submission | ⏳ Pendiente: `train/submission_notebook.ipynb` |
| Datos | Solo los oficiales de la competencia (`train.npz`, `test.npz`, `static.npz`) |

## Pruebas

```bash
node --test app/test_plan_senderismo.mjs app/test_acceso_senderismo.mjs "app/tests/tracking/*.test.mjs" "app/senderismo_web/sar/*.test.mjs"
python app/test_riesgo.py
cd app && python -m unittest discover -s tests/weather -p "test_*.py"
```

Las pruebas en navegador (`app/tests/**/*.e2e.mjs`) necesitan Playwright y, para el SOS, un proyecto de Supabase con cuentas de prueba.

## Estructura

```text
app/senderismo.py          servidor: web + API del pronóstico
app/weather/               servicio meteorológico: GFS, caché, registro y carga de modelos
app/senderismo_web/        la app (Senda, AndesSAR, seguimiento GPS); sin paso de compilación
models/                    pesos, registro y manifiestos del modelo
train/                     entrenamiento y notebooks
supabase/                  migraciones y pruebas de permisos (cuentas, grupos, SOS, misiones)
docs/                      API, despliegue, integración de modelos, backend GPS
android/                   empaquetado Android (Capacitor)
```

Otros prototipos del equipo que siguen en el repositorio: `app/quema_segura.py`, sobre riesgo de quemas agrícolas, y `app/ejemplo_producto.py`, el ejemplo de la plantilla.

## Licencia y créditos

Código bajo licencia [MIT](LICENSE). Datos del reto: Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP), a partir de Carhuancho et al. (2025), *Artificial Intelligence in Geosciences* 6, 100143, https://doi.org/10.1016/j.aiig.2025.100143. Las atribuciones de mapas, imágenes y fotos están en [Fuentes y créditos](app/senderismo_web/creditos.html).

Prototipo: AndesSAR no está conectado con los servicios de emergencia. El pronóstico es un apoyo y no garantiza la seguridad.
