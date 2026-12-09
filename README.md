# AndesGuard AI

**BurrosMX · Hackathon IA PUCP 2026**

AndesGuard AI usa un pronóstico meteorológico de **3 km** para planear caminatas y organizar búsquedas en la Cordillera Blanca, Áncash. **Senda** ayuda a elegir una ruta y una hora de salida. **AndesSAR** recibe alertas de la aplicación y reúne la ubicación, el recorrido y el pronóstico para planificar una búsqueda.

El modelo activo, **INIT53**, transforma el GFS de aproximadamente 27 km en campos de temperatura, humedad y viento. Es uno de los dos modelos que BurrosMX presentó en Kaggle.

[Probar AndesGuard AI](https://andesguard.jimbotz.com/#perfiles) · [Ver el video de presentación](https://youtu.be/5OgewpO8Agg)

[Competencia en Kaggle](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026) · [Notebook de la entrega](train/submission_notebook.ipynb) · [Pesos de INIT53](https://drive.google.com/drive/folders/1J-ZaxTfRw5kfb5IaJzakGTnBhKfQ2yWK)

## Usuarios de prueba

Para entrar a [la app desplegada](https://andesguard.jimbotz.com/#perfiles):

| Perfil | Correo | Contraseña |
| --- | --- | --- |
| Senda (senderista) | `senderista@jurado.andesguard.invalid` | `senderista` |
| AndesSAR (rescatista) | `rescatista@jurado.andesguard.invalid` | `rescatista` |

## Contenido

- [Usuarios de prueba](#usuarios-de-prueba)
- [Qué puedes hacer](#qué-puedes-hacer)
- [Instalación local](#instalación-local)
- [Cuentas, grupos y SOS con Supabase](#cuentas-grupos-y-sos-con-supabase)
- [Demostración de punta a punta](#demostración-de-punta-a-punta)
- [Arquitectura y API](#arquitectura-y-api)
- [Modelo y reproducibilidad](#modelo-y-reproducibilidad)
- [Despliegue con Docker y HTTPS](#despliegue-con-docker-y-https)
- [Android y PWA](#android-y-pwa)
- [Pruebas](#pruebas)
- [Solución de problemas](#solución-de-problemas)
- [Estructura, contribuciones y créditos](#estructura-del-repositorio)

## Qué puedes hacer

| Perfil | Funciones |
| --- | --- |
| **Senda** | Comparar destinos y horarios con **La mejor salida** y **Lo que GFS no ve**. Revisar el pronóstico a la hora de paso por cada tramo, el mapa 2D/3D, el perfil de elevación, el transporte desde Huaraz y la hora prevista de regreso. |
| **Seguimiento** | Registrar la ubicación por GPS, avisar de un desvío, guardar rutas, exportar GPX y sincronizar posiciones pendientes cuando regresa la conexión. Con una cuenta configurada, compartir el plan y la ubicación con el grupo y enviar un SOS de prueba. |
| **AndesSAR** | Recibir y confirmar alertas, consultar la última ubicación compartida, la ruta, la ficha de la persona y el clima del lugar. Revisar excursiones vencidas, asignar misiones, dividir la zona en sectores, analizar el tiempo por sector y exportar informes JSON y geometrías GeoJSON. |
| **Herramientas meteorológicas** | Comparar el GFS y el modelo para la misma hora, consultar series de hasta 72 h y evaluar ventanas operativas con los límites configurados para un dron o una brigada. |

**Alcance del prototipo.** La cobertura de 3 km corresponde a la región del reto en la Cordillera Blanca. Varios tramos de un sendero pueden caer en la misma celda. El modelo estima temperatura, humedad y viento medio. Las ventanas evalúan los límites introducidos por el usuario con esas variables. El SOS de este prototipo llega al panel de AndesSAR. Usa personas e incidentes ficticios en las demostraciones. Para una emergencia real, contacta a los servicios oficiales.

## Instalación local

### 1. Clona el repositorio y prepara Python

Usa **Git** y **Python 3.12 o 3.13**. Reserva espacio para el entorno de Python, los datos de Kaggle, aproximadamente **2,2 GB de pesos de INIT53** y los activos generados. El servidor y el frontend web arrancan desde Python. Node.js se usa para las pruebas de JavaScript y el empaquetado Android.

```bash
git clone --config core.autocrlf=false https://github.com/Jimbotz/BurrosMX-Hackathon-IA-PUCP-2026.git
cd BurrosMX-Hackathon-IA-PUCP-2026
```

**Linux o macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si PowerShell restringe la activación, usa `.\.venv\Scripts\python.exe` en lugar de `python` en los comandos. El clon conserva los saltos de línea porque el servicio calcula huellas sobre archivos fuente y artefactos.

### 2. Coloca los datos y pesos

Descarga los archivos desde la pestaña [Data de Kaggle](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data) con una cuenta autorizada. Conserva los archivos oficiales sin modificar.

| Archivo | Uso |
| --- | --- |
| `data/static.npz` | Grillas y campos estáticos del reto. Requerido para el pronóstico del modelo. |
| `data/train.npz` | Generación de los activos de INIT53. |
| `data/test.npz` | Pronóstico histórico, validación operativa y reproducción de la entrega. |
| `data/sample_submission.csv` | Esquema y orden de filas para reproducir los envíos. |

Descarga los cuatro paquetes del [Drive de BurrosMX](https://drive.google.com/drive/folders/1J-ZaxTfRw5kfb5IaJzakGTnBhKfQ2yWK) y extráelos con esta distribución. Conserva el nombre y la estructura interna de cada ejecución.

| Paquete | Directorio |
| --- | --- |
| `CHECKPOINTS_FUSION41.zip` | `models/fusion41/` |
| `CHECKPOINTS_R17_VERIFIED.zip` | `models/r17/` |
| `CHECKPOINTS_R30.zip` | `models/r30/` |
| `CHECKPOINTS_DATA01_DATA03.zip` | `models/data01_data03/` |

Copia el archivo estático a la ruta que usan los correctores. En Bash usa `cp`. En PowerShell usa `Copy-Item`.

```bash
cp data/static.npz train/reproducibility/correctores/static.npz
```

```powershell
Copy-Item data/static.npz train/reproducibility/correctores/static.npz
```

Desde la raíz del repositorio, genera los activos a partir del entrenamiento oficial y ejecuta el preflight.

```bash
python train/reproducibility/fusion41_engine.py --freeze-only --data data --assets model_assets
python train/reproducibility/fusion41_engine.py --weights models --preflight
```

Espera `found: 214`, `required: 214` e `issues: {}`. Para los ocho miembros DATA01/DATA03 sin hash histórico, el servicio usa las huellas de [`evidence/preflight.json`](evidence/preflight.json). También comprueba la identidad del conjunto al activarlo. Si informa una huella distinta de la aprobada, consulta [Solución de problemas](#solución-de-problemas).

### 3. Arranca y verifica el servicio

```bash
python app/senderismo.py
```

Abre [localhost:8000](http://localhost:8000). Sin configurar Supabase puedes explorar el mapa, planear rutas y probar las vistas locales. El pronóstico en vivo necesita acceso a Open-Meteo y los archivos del paso anterior.

1. Abre [el estado del servicio](http://localhost:8000/api/meteo/status). Para la configuración principal busca `model.id: init53`, `model.available: true` y `model.fallback.used: false`. Este endpoint informa el estado de los artefactos y de la caché sin descargar el GFS ni ejecutar una inferencia.
2. Abre [un pronóstico en vivo para Laguna 69](http://localhost:8000/api/pronostico/laguna69?modo=vivo). Comprueba `meta.modeloId`, `meta.modeloVersion` y la hora de inicio. La primera consulta puede tardar varios minutos en CPU. El servidor reutiliza el resultado en consultas posteriores.
3. En **GFS vs. modelo**, elige **En vivo** y verifica la fecha y el nombre del modelo. Para revisar el ejemplo de julio de 2024, instala `test.npz` y selecciona el modo histórico.

**Arranque alternativo para desarrollo.** Con los pesos compactos incluidos y `data/static.npz`, puedes seleccionar R13 de forma explícita. Usa esta opción para probar la interfaz con un modelo más pequeño. La evaluación del producto entregado corresponde a INIT53.

```bash
ANDESGUARD_MODEL=r13 python app/senderismo.py
```

```powershell
$env:ANDESGUARD_MODEL = 'r13'
python app/senderismo.py
# Al terminar, elimina la selección explícita para volver al registro.
Remove-Item Env:ANDESGUARD_MODEL
```

**Vista previa sin datos ni pesos.** Usa `node app/tests/serve.mjs 8000` desde la raíz y abre [la vista de AndesSAR](http://127.0.0.1:8000/senderismo_web/index.html#sar-mas) o [la simulación de seguimiento](http://127.0.0.1:8000/senderismo_web/tracking/prueba.html?simular). El servidor estático permite revisar la interfaz. Para probar el clima en AndesSAR selecciona **Demostración sintética**. Usa otro puerto si el servidor Python ya ocupa el 8000.

## Cuentas, grupos y SOS con Supabase

La configuración de Supabase habilita autenticación, perfiles, expediciones compartidas, alertas y misiones sincronizadas. El seguimiento local guarda posiciones y alertas pendientes en IndexedDB. Su envío y recepción requieren conexión.

1. Crea un proyecto de Supabase y aplica los archivos de [`supabase/migrations/`](supabase/migrations/) en orden cronológico. Puedes usar el SQL Editor o `supabase db push` en un proyecto enlazado. Aplica también las migraciones de ruta real y personas para usar las funciones más recientes.
2. Copia [`config.example.mjs`](app/senderismo_web/services/config.example.mjs) a `app/senderismo_web/services/config.mjs`. Completa `SUPABASE_URL` y `SUPABASE_KEY` con la clave **publishable** o **anon** del proyecto. Mantén las claves `service_role` y `secret` en el servidor, fuera de la web, la APK y el repositorio.
3. Registra dos cuentas de prueba, una para Senda y otra para AndesSAR. El rol de la segunda lo asigna un administrador después de crear la cuenta. En el SQL Editor de tu proyecto, cambia el correo del ejemplo por el de esa cuenta.

   ```sql
   update public.profiles
   set role = 'rescuer'
   where id = (
     select id from auth.users where email = 'rescatista@ejemplo.pe'
   );
   ```

4. Para acceso con Google en la web, configura el proveedor en Supabase, registra el callback `https://<proyecto>.supabase.co/auth/v1/callback` en Google y agrega el origen de la app a las URL permitidas en Supabase. En Android, usa el inicio de sesión por correo.

Una vez configurado el backend, inicia sesión para entrar a la app. Las políticas de seguridad por fila (RLS) controlan el acceso a ubicaciones, expediciones, alertas y misiones. Revisa la [guía de GPS y backend](docs/GPS_BACKEND.md) para configurar las cuentas de prueba y comprobar los permisos.

## Demostración de punta a punta

1. **Pronóstico.** En la web, abre **Más → GFS vs. modelo** y compara GFS e INIT53 en vivo para la misma variable y hora. En **Clima**, selecciona un lugar para abrir su serie por hora.
2. **Planificación.** En Senda, abre Churup, revisa el pronóstico por tramo y consulta **Cómo llegar y tu día**. Confirma una hora de salida y revisa la vuelta prevista.
3. **Seguimiento.** Abre [la simulación de Churup](http://localhost:8000/#seguimiento/churup?simular) en una sesión de senderista. Prueba el aviso de desvío y la cola de posiciones pendientes. Etiqueta el recorrido como simulado.
4. **Alerta.** Con dos sesiones independientes y Supabase configurado, envía un SOS de prueba y ábrelo en **SOS recibidos** de AndesSAR. Comprueba la última posición compartida, la ruta y el pronóstico en ese lugar.
5. **Misión.** Crea la misión desde la alerta. Revisa los sectores, analiza su clima, compara una hora con los límites de un equipo y abre el informe. Marca el SOS como atendido y verifica que Senda reciba la confirmación. Cierra el incidente de prueba al terminar.

## Arquitectura y API

```mermaid
flowchart LR
    GFS["NOAA GFS vía Open-Meteo"] --> API["Servicio Python"]
    Kaggle["GFS oficial de Kaggle en modo histórico"] --> API
    API --> Modelo["INIT53 con salida de 3 km"]
    Modelo --> Cache["Caché por región y bloque de pronóstico"]
    Cache --> Senda["Senda"]
    Cache --> SAR["AndesSAR"]
    Senda <--> Supabase["Supabase Auth, PostgreSQL y Realtime"]
    SAR <--> Supabase
```

El servidor Python sirve la web y la API desde el mismo origen. Los mapas 2D usan Leaflet y los 3D usan MapLibre. Las teselas regionales salen de SQLite y la preparación de Android las incorpora al paquete. El pronóstico se comparte entre rutas y perfiles. En la API, las marcas de tiempo se expresan en ISO 8601, las coordenadas usan WGS84 y los polígonos GeoJSON usan el orden longitud, latitud.

| Método y ruta | Uso |
| --- | --- |
| `GET /api/meteo/status` | Estado del modelo, versión de inferencia, respaldo, proveedor y caché. |
| `GET /api/pronostico/{ruta}?modo=vivo\|historico` | Pronóstico por puntos de un sendero durante 72 h. Prueba con `laguna69` o `churup`. |
| `GET /api/meteo/grid` | Campo completo por hora y variable. Fuente `ia` o `gfs`. |
| `POST /api/meteo/puntos` | Series horarias por coordenadas, en una consulta para varios puntos. |
| `POST /api/meteo/sectores` | Estadísticas horarias para uno o más polígonos GeoJSON. |
| `GET /teselas/{tipo}/{z}/{x}/{y}.{ext}` | Imágenes satelitales y teselas de relieve. |

**Ejemplo histórico** con el `test.npz` oficial disponible. La fecha de la consulta es el 15 de julio de 2024.

```bash
curl 'http://localhost:8000/api/meteo/grid?mode=historico&source=ia&model=init53&variable=temperature_c&time=2024-07-15T08:00:00Z'
```

En PowerShell puedes usar `Invoke-RestMethod` con la misma URL. Para los contratos de datos, unidades, cobertura, errores y límites de cada operación, consulta la [documentación de la API meteorológica](docs/WEATHER_API.md).

## Modelo y reproducibilidad

### Entregas seleccionadas

| Envío | Puntaje público de Kaggle | Uso |
| --- | ---: | --- |
| **INIT53** | **0,52746** | Modelo activo del producto y envío seleccionado. |
| **SPLIT81 TU** | **0,52787** | Segundo envío seleccionado. |

INIT53 combina **FUSION41**, un ensamble de 214 miembros organizado en 15 etapas, con correctores ajustados con datos oficiales. La entrada GFS tiene **17 × 13** celdas. La salida reproduce la grilla objetivo WRF de **70 × 35** celdas a 3 km para humedad relativa, temperatura y los componentes U y V del viento. El motor calcula las horas de evaluación de Kaggle, cada **3 h UTC**. La aplicación interpola linealmente los valores intermedios para mostrar series horarias.

El [registro](models/registry.json) selecciona el motor, registra la entrega asociada y enlaza el informe operativo aprobado. Los puntajes de la tabla corresponden al leaderboard **público**. El informe operativo incluido usa datos históricos del reto para comprobar la ejecución.

### Cómo reproducir

- **Notebook.** Abre [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb) con el entorno Python. Las etapas intensivas se habilitan por separado. Para la reproducción integral desde el notebook, consulta `BURROSMX_RUN_FULL_REPLAY` y las rutas de entrada indicadas en el propio notebook.
- **Validación operativa.** Con `test.npz` y los activos del modelo instalados, ejecuta los comandos de abajo. El informe aprobado en el ZIP registra 214 miembros y una ejecución histórica de 87 h con forma `(87, 70, 35, 4)` y cero valores no finitos. [Informe operativo de INIT53](models/validaciones/init53-ed9ac1922efa.json).

  ```bash
  cd app
  python -m weather.validar_modelo init53 --inferencia --salida ../validacion-init53.json
  cd ..
  ```

- **Reproducción de los envíos.** Prepara el entorno descrito en la [entrega técnica](README_ENTREGA.md). El entorno original de reproducción usa PyTorch con CUDA. Descarga los datos oficiales y, para verificar paridad, coloca las tres referencias históricas autorizadas en `repro_inputs/`. Ejecuta desde la raíz.

  ```bash
  python train/reproducibility/fusion41_engine.py --weights models --assets model_assets --data data --references repro_inputs --output repro_output/full_replay --device cuda
  ```

  La ejecución genera `replay_init53.csv`, `replay_split81_tu.csv` y `full_replay_report.json` en la ruta de salida. El estado `HISTORICAL_PARITY_WITHIN_DIAGNOSTIC_TOLERANCE` requiere las tres referencias y el cumplimiento de los umbrales del motor. Si faltan referencias, el motor informa `REVIEW_REQUIRED` aunque se hayan generado predicciones. Esta comprobación se refiere a la inferencia histórica con los pesos preparados. La validación de un despliegue se hace consultando su modelo y su pronóstico en vivo.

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
