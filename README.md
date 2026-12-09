
## Despliegue con Docker y HTTPS

El [Dockerfile](Dockerfile) prepara Python 3.13 y las dependencias de CPU fijadas. [Compose](deploy/compose.yaml) monta los datos, pesos y activos en solo lectura, guarda la caché en un volumen y pone Caddy delante de la app.

1. Instala Docker con Compose. Completa en el host [los pasos de datos y pesos](#2-coloca-los-datos-y-pesos) y genera `model_assets/`. Si usarás cuentas, deja listo `services/config.mjs` antes de construir la imagen.
2. Apunta el DNS del dominio al servidor y permite el acceso a los puertos 80 y 443 para Caddy.
3. Desde la raíz, ejecuta una de estas variantes y cambia el dominio por el tuyo.

   ```bash
   DOMINIO=demo.ejemplo.org docker compose -f deploy/compose.yaml up -d --build
   ```

   ```powershell
   $env:DOMINIO = 'demo.ejemplo.org'
   docker compose -f deploy/compose.yaml up -d --build
   ```

4. Abre `https://<dominio>/api/meteo/status`, verifica que el modelo efectivo sea INIT53 y realiza una consulta en vivo antes de compartir el enlace. Para revisar el arranque, ejecuta `docker compose -f deploy/compose.yaml logs --tail=100 app` con `DOMINIO` configurado.

| Variable | Función |
| --- | --- |
| `PORT` | Puerto HTTP de la app. Por defecto, `8000`. |
| `ANDESGUARD_MODEL` | Selección explícita. Si se omite, usa el modelo activo del registro. |
| `ANDESGUARD_MODEL_FALLBACK` | Respaldo explícito. Si se omite y el modelo seleccionado es rechazado, el pronóstico queda indisponible. |
| `ANDESGUARD_DATA_DIR` / `ANDESGUARD_MODEL_REGISTRY` | Rutas a los datos y al registro, respectivamente. |
| `ANDESGUARD_CACHE_DIR` | Directorio de caché con permiso de escritura. Compose usa un volumen. |
| `ANDESGUARD_GFS_REFRESH_HOURS` | Intervalo de actualización. La configuración local usa 2 h y el Compose incluido usa 6 h. |
| `ANDESGUARD_TORCH_THREADS` | Número de hilos de PyTorch por proceso. |
| `ANDESGUARD_CORS_ORIGINS` | Lista de orígenes permitidos separados por comas. Por defecto, `https://localhost,capacitor://localhost`. |

La salida del servidor hacia Open-Meteo es necesaria para el modo en vivo. Distingue la latencia de una consulta a la caché del tiempo de la primera inferencia. Si la app está sirviendo un pronóstico anterior, comprueba el aviso de vigencia antes de usar la información. [Guía de despliegue](docs/WEATHER_DEPLOYMENT.md).

## Android y PWA

**PWA.** Abre el sitio por HTTPS para instalarlo y usar geolocalización y almacenamiento sin conexión en un teléfono. `localhost` sirve para desarrollo en la misma máquina. Abre la app y prepara el mapa de la zona mientras tengas conexión. La disponibilidad de cartografía web sin conexión depende de lo guardado en el dispositivo.

**Android.** Necesitas **Node.js 22.x o posterior**, **JDK 21**, **Android SDK 36** y Platform Tools para probar en un dispositivo. Conserva el archivo SQLite completo en `app/cartografia_senderismo/region.sqlite`. Los comandos de Capacitor preparan la app, los recursos y las teselas para Android.

```bash
npm ci
python scripts/preparar_android.py
npx cap sync android
cd android
./gradlew assembleDebug
```

En Windows, el último comando es `.\gradlew.bat assembleDebug`. La APK de prueba queda en `android/app/build/outputs/apk/debug/app-debug.apk`. Para utilizar un servidor publicado, establece `ANDESGUARD_API_URL=https://<dominio>` **antes** de preparar los recursos o configura el servidor desde **Más → Servidor de pronóstico** dentro de la app. Para desarrollo local con ADB, usa `adb reverse tcp:8000 tcp:8000` y `http://127.0.0.1:8000`.

La APK incorpora la cartografía local. El pronóstico actual, la sincronización y la entrega de alertas necesitan conexión. El seguimiento documentado es en primer plano. Consulta la [guía de AndesSAR y Android](docs/README_ANDESSAR.md) para más detalles.

## Pruebas

Ejecuta las pruebas de JavaScript desde la raíz con una versión reciente de Node.js. Estas cubren planificación, transporte, navegación, seguimiento y AndesSAR.

```bash
node --test app/test_plan_senderismo.mjs app/test_acceso_senderismo.mjs "app/senderismo_web/*.test.mjs" "app/senderismo_web/sar/*.test.mjs" "app/tests/tracking/*.test.mjs"
```

Para las pruebas de Python, activa el entorno del proyecto. La prueba de riesgo usa `data/static.npz`.

```bash
python app/test_riesgo.py
cd app
python -m unittest discover -s tests/weather -p "test_*.py"
cd ..
```

Las suites se invocan con `node --test`. El script `npm test` del paquete es un marcador. Para las pruebas adicionales, instala las dependencias indicadas en un directorio de pruebas separado y ejecuta desde ese directorio, sustituyendo `<repo>` por la ruta absoluta del repositorio.

| Prueba | Dependencias y comando |
| --- | --- |
| Seguimiento en navegador | `npm install playwright-core` en el directorio de pruebas. Ejecuta `node --test "<repo>/app/tests/tracking/e2e/local.e2e.mjs"`. Usa Edge por defecto o define `PW_CHANNEL=chrome` si tienes Chrome. |
| Ciclo de SOS con Supabase | Usa el mismo entorno de navegador y un proyecto de prueba. Define `E2E_HIKER_A`, `E2E_HIKER_B`, `E2E_RESCUER` y `E2E_PASSWORD` como se describe en la [guía del backend](docs/GPS_BACKEND.md). Ejecuta `node --test "<repo>/app/tests/tracking/e2e/supabase.e2e.mjs"`. |
| Base de datos y RLS | `npm install @electric-sql/pglite@0.3` en el directorio de pruebas. Ejecuta `node --test "<repo>/supabase/tests/rls.test.mjs" "<repo>/supabase/tests/seed_demo.test.mjs"`. |

## Solución de problemas

| Síntoma | Qué revisar |
| --- | --- |
| `model_unavailable` o HTTP 503 | Abre `/api/meteo/status`. Confirma `static.npz`, la copia para los correctores, `model_assets/`, los 214 pesos y la versión efectiva. En Docker verifica los montajes. |
| Error de hash o de identidad validada | Compara los datos y pesos con el manifiesto. En Windows, comprueba que el checkout no cambió los saltos de línea y prueba con un clon limpio. Si regenerar los activos produce una huella distinta, genera un nuevo informe con `weather.validar_modelo --inferencia` y vincula el informe revisado siguiendo [el procedimiento de activación](docs/MODEL_INTEGRATION.md). |
| El mapa aparece vacío | Verifica que `region.sqlite` sea un SQLite completo. Si la vista 3D queda indisponible por WebGL, usa el mapa 2D. |
| Inicio de sesión o SOS sin sincronizar | Revisa el archivo `services/config.mjs`, las migraciones, la conectividad y los roles. Confirma el cambio de estado desde dos sesiones independientes. |
| Geolocalización bloqueada en el teléfono | Comprueba los permisos y abre la web por HTTPS. En un entorno de escritorio, prueba desde `localhost`. |
| La APK carece de pronóstico en vivo | Revisa la URL en **Servidor de pronóstico**, el endpoint de estado y los orígenes admitidos. |

## Estructura del repositorio

```text
app/
├── senderismo.py                Servidor web y API de rutas
├── weather/                     Modelo, API meteorológica, Open-Meteo y caché
├── senderismo_web/              Frontend de Senda, AndesSAR y seguimiento
├── cartografia_senderismo/      Teselas de la región y datos cartográficos
└── tests/                       Pruebas meteorológicas y de navegador
android/                        Proyecto de Capacitor para Android
data/                           Datos oficiales descargados aparte
deploy/                         Compose, Caddy y herramientas de arranque
docs/                           Guías técnicas y decisiones del proyecto
evidence/                       Informes, hashes y evidencias de reproducibilidad
models/                         Registro, validaciones y directorios de pesos
scripts/                        Preparación de recursos y compilación Android
supabase/                       Migraciones, políticas y pruebas de base de datos
train/                          Notebook, entrenamiento y motor de reproducción
```

### Documentación de referencia

- [Reporte del producto](REPORTE_PRODUCTO.md) y [entrega técnica](README_ENTREGA.md). Algunas notas describen el corte provisional con R13. Para el modelo activo y su informe, consulta el [registro vigente](models/registry.json).
- [Integración y activación de modelos](docs/MODEL_INTEGRATION.md), [documentación de pesos](models/README.md) y [preparación de datos](data/README.md).
- [API y contratos](docs/WEATHER_API.md), [despliegue](docs/WEATHER_DEPLOYMENT.md) y [pruebas de rendimiento](docs/WEATHER_BENCHMARKS.md). Revisa qué modelo y entorno se midieron antes de reutilizar una cifra.
- [GPS, cuentas y Supabase](docs/GPS_BACKEND.md), [AndesSAR y Android](docs/README_ANDESSAR.md) y [fuentes cartográficas y créditos](app/senderismo_web/creditos.html).

### Contribuciones

Para reportar un problema, abre un [issue](https://github.com/Jimbotz/BurrosMX-Hackathon-IA-PUCP-2026/issues) con los pasos para reproducirlo, la plataforma y, si aplica, `model.model_version`. Usa datos ficticios en capturas y reportes. Para proponer un cambio, abre un pull request con las pruebas que ejecutaste. Mantén fuera del repositorio las credenciales, los datos restringidos de Kaggle y las ubicaciones de personas reales.

### Equipo, fuentes y licencia

**Integrantes de BurrosMX**

Jayme Said Barbosa Hernandez, Guillermo Carreto Sánchez, Aishlinn Ivette Samperio Ortiz y Samuel Soriano Chavez.

Proyecto desarrollado para la **Hackathon IA PUCP 2026**, organizada por el Developer Student Club PUCP y el Grupo de Inteligencia Artificial PUCP. Los datos del reto se basan en el trabajo de [Carhuancho et al., 2025](https://doi.org/10.1016/j.aiig.2025.100143). El pronóstico global proviene de NOAA GFS vía Open-Meteo. La cartografía usa trazados de OpenStreetMap, imágenes Sentinel-2 y relieve Copernicus DEM GLO-30.

El código del repositorio se distribuye bajo la [licencia MIT](LICENSE). Los datos, pesos y recursos de terceros se rigen por sus propios términos de acceso y uso. Consulta las [atribuciones de la aplicación](app/senderismo_web/creditos.html).
