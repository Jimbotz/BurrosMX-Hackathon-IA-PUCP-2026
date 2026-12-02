# AndesGuard AI — relevo de desarrollo de AndesSAR y Android

**BurrosMX · Hackathon IA PUCP 2026 · Corte: 2 de diciembre de 2026**

Repositorio: https://github.com/Jimbotz/BurrosMX-Hackathon-IA-PUCP-2026

Este documento permite continuar el módulo de búsqueda y rescate sin depender del trabajo diario de los otros dos integrantes. Complementa, no sustituye, el README general de Senda.

## 1. Punto de partida

- Rama de trabajo original: `feature/sar`.
- Rama de integración del equipo: `propuesta_andesguard` (no `main`).
- Último commit remoto confirmado al preparar este documento: `418e448` (ventanas operativas y perfiles). La fase 8.8 de cartografía y tarjetas móviles está aplicada y validada funcionalmente por el desarrollador original; debe publicarse junto con este README antes del relevo. Comprueba el nuevo HEAD con `git log -1 --oneline`.
- No reapliques los instaladores de fases anteriores si los archivos ya están en Git.
- Propuesta para el relevo: crear `feature/sar-relevo` desde el HEAD actualizado de `origin/feature/sar`; entregar PR hacia `feature/sar`. Coordinar después el PR de `feature/sar` hacia `propuesta_andesguard`. Si el responsable original prefiere continuar directamente en `feature/sar`, usar solo esa rama y no trabajar simultáneamente sobre los mismos archivos.

```powershell
git clone https://github.com/Jimbotz/BurrosMX-Hackathon-IA-PUCP-2026.git
cd BurrosMX-Hackathon-IA-PUCP-2026
git fetch origin
git switch -c feature/sar-relevo origin/feature/sar
git log -1 --oneline
git status --short
Test-Path app/senderismo_web/sar/map-interaction.mjs
```

Si ya tienes el repositorio, omite el clone; comprueba primero que no haya cambios locales sin guardar. Si la rama de relevo ya existe, recupérala en vez de crearla otra vez. No usar `git reset --hard`, `git clean -fd`, force push ni `git add .` indiscriminadamente. El archivo no rastreado `train/exportar_r16_oof.py` de la máquina original no pertenece a SAR.

## 2. Objetivo del producto

La competencia pide downscaling meteorológico: GFS de aproximadamente 27 km (17 × 13) a una grilla objetivo WRF de 3 km (70 × 35), para temperatura, humedad relativa y componentes U/V del viento. AndesGuard AI integra dos perfiles: Senda (senderismo y prevención) y AndesSAR (planificación de búsqueda y rescate). El modelo del equipo es la fuente principal de predicción; GFS es referencia de comparación. La interfaz SAR usa velocidad de viento derivada de las componentes cuando se integra el backend. No confundir la grilla sintética de demostración con la grilla geográfica real ni la diferencia IA–GFS con error frente a observaciones.

La aplicación es un prototipo, sin conexión a servicios oficiales de emergencia. Usar exclusivamente incidentes ficticios. Las ventanas son compatibilidad con límites definidos por el usuario para variables modeladas; no autorizan vuelos ni garantizan seguridad. No se consideran ráfagas, viento en altura de vuelo, precipitación, visibilidad, obstáculos, autonomía o riesgos médicos.

## 3. Reparto de responsabilidades

| Rama | Responsabilidad | Archivos / límites |
|---|---|---|
| `feature/sar` / `feature/sar-relevo` | AndesSAR, UX web/móvil, informes, exportación, empaquetado Android | `app/senderismo_web/sar/`, `android/`, scripts Android, CSS y recursos propios; cambios mínimos en archivos compartidos |
| `feature/gps-backend` | GPS, seguimiento, rutas guardadas, IndexedDB, Supabase, autenticación, RLS, SOS y tiempo real | `app/senderismo_web/tracking/`, `services/`, `supabase/`, documentación correspondiente |
| `feature/weather-ai` | Entrenamiento, inferencia, GFS, APIs meteorológicas, caché | `app/senderismo.py`, `app/gfs_forecast.py`, `app/weather/`, `train/`, `models/`, datos y contratos del backend |

No implementar de nuevo el GPS/SOS, el backend ni el modelo. No fusionar las otras ramas por iniciativa propia. Coordinar cualquier cambio de contrato o archivo compartido (`app.js`, `index.html`, `sw.js`, manifiestos, configuración nativa y dependencias) antes de integrar. Se puede avanzar y probar SAR con datos sintéticos sin esperar al backend. La integración final se hace en `propuesta_andesguard`, previa revisión.

## 4. Estado funcional

| Funcionalidad | Estado al relevo |
|---|---|
| Selector de perfiles y navegación independiente SAR | Implementado, probado web y Android |
| Misiones ficticias: CRUD, posición conocida, estado | Implementado; almacenamiento local |
| Cartografía Sentinel-2, área convexa, sectores 2–5 por eje, GeoJSON web | Implementado |
| Capas IA/GFS de temperatura, humedad y viento, hora, opacidad | Implementado en demo; API real pendiente |
| Estadísticas por sector, comparación temporal, cobertura, celdas compartidas | Implementado en demo |
| Perfiles de dron/brigada, límites configurables | Implementado, persistencia comprobada en emulador |
| Ventanas operativas: 24 muestras, IA/GFS, motivos y agrupación | Implementado en demo |
| Controles junto al mapa, centrado, ampliación, selección y tarjetas móviles | Fase 8.8; usuario reporta funcionamiento correcto; publicar antes del relevo |
| APK debug y mapas empaquetados | Compilación e instalación en emulador comprobadas; ~89 MiB |
| Informes SAR | Vista previa, informe JSON y sectores GeoJSON |
| Exportación nativa | Selector de destino y menú de compartir de Android para JSON y GeoJSON |
| GPS, Supabase, SOS, pronóstico real, ventanas Senda | Pendiente de integración con responsables respectivos |
| Identidad gráfica de inicio | Android usa la marca de montaña de AndesGuard y el verde de la PWA |
| Release y pruebas en dispositivo físico | Pendiente |

Se observaron resultados sintéticos de 5/24 muestras compatibles IA y 0/24 GFS para dron ficticio, y 24/24 IA y 15/24 GFS para brigada ficticia. Demuestran que se aplican los límites, no que el modelo IA sea más exacto o que operar sea seguro. Los resultados de web y Android son independientes mientras no haya sincronización.

## 5. Arquitectura y puntos de entrada

Una sola interfaz HTML/CSS/JavaScript modular; no crear un segundo frontend nativo ni migrar a React. Capacitor 8.6.3 empaqueta el mismo frontend para Android; Python sirve la versión web. Leaflet 2D para SAR y MapLibre 3D para Senda. La cartografía local se extrae de `app/cartografia_senderismo/region.sqlite` al empaquetar.

```text
app/senderismo_web/
  app.js, index.html, sw.js            # navegación global, recursos compartidos y caché PWA
  perfiles.mjs, andesguard.css        # selección de perfil y estilos comunes
  sar/
    index.mjs, navigation.mjs/css     # centro SAR, navegación, misión recordada, protección de cambios
    mission-store.mjs, mission-ui.mjs, missions.css
    search-geometry.mjs              # geometría, REGION y división de sectores
    search-map.mjs/css               # Leaflet, edición y vista meteorológica de solo lectura
    map-interaction.mjs              # helpers de selección y controles (8.8)
    weather-grid.mjs, weather-map.mjs/css
    sector-weather.mjs, sector-weather-ui.mjs, sector-weather.css
    equipment-store.mjs, equipment-ui.mjs
    operational-windows.mjs, operational-windows-ui.mjs/css
    *.test.mjs
android/                             # proyecto Capacitor/Gradle
scripts/preparar_android.py           # genera mobile-dist desde frontend y cartografía
scripts/actualizar_android.ps1        # prepara, sincroniza, compila, opcionalmente instala
capacitor.config.json                # com.burrosmx.andesguard; webDir mobile-dist
package.json, package-lock.json      # dependencias Node/Capacitor
```

Rutas hash: `#perfiles`, `#inicio` (Senda), `#sar`, `#sar-misiones`, `#sar-mapa[/id]`, `#sar-meteo[/id]`, `#sar-mas`, `#sar-equipos`, `#sar-ventanas`, `#sar-informes[/id]`. Para una nueva ruta, revisar `SAR_PAGES`, `navigate` en `app.js`, acceso en `sar/index.mjs`, estado de barra inferior, funciones de limpieza y precaché de `sw.js`. No romper las rutas de Senda. Mantener encabezado, áreas seguras Android y barra inferior, sin desbordamientos.

Persistencia: `createMissionStore()` usa `andesguard:sar:missions:v1`; `createEquipmentStore()` usa `andesguard:sar:equipment:v1`. Las misiones contienen ID, título, tipo, estado, descripción, coordenadas y, si existe, `search_plan` con geometría, superficie aproximada, grid y sectores (id, geometry, area_km2). Los datos no se sincronizan entre navegador y Android. Reutilizar estas API; no cambiar sus esquemas ni borrar almacenamiento sin migración. No persistir información real de personas. La selección de sector en 8.8 es de la vista actual, no una asignación automática a ventanas. La ampliación solo modifica altura visible del mapa, no resolución de teselas (zoom nativo máx. 13, digital hasta 16).

## 6. Contrato meteorológico existente

El frontend espera `GET /api/meteo/grid?mode=...&source=...&variable=...&time=...` (revisar `weather-grid.mjs` para codificación exacta). Modos: `vivo`, `historico`, `demo` (local, no llama a la API). Fuentes: `ia`, `gfs`. Variables: `temperature_c`, `humidity_pct`, `wind_speed_mps`. Tiempo ISO 8601; presentación `America/Lima`. En histórico, el motor de ventanas usa 15 de julio de 2024, 00:00 hora Perú, y 24 muestras; el modo vivo usa la hora UTC truncada actual y 23 siguientes.

En `app/fusion`, el servidor Python expone este endpoint y reutiliza el ensamble de Senda. La IA devuelve su grilla WRF nativa de 70 × 35 (~3 km) y GFS devuelve su grilla de entrada de 17 × 13 (~27 km). El backend convierte kelvin a °C y calcula la velocidad del viento a partir de U y V. El modo histórico usa `data/test.npz` y el modo en vivo consulta NOAA GFS vía Open-Meteo. Ambos comparten la caché de inferencia de Senda.

La respuesta contiene `{meta, latitudes, longitudes, values}`. Los ejes son monotónicos, la matriz tiene orden [latitud][longitud] y los valores faltantes se representan con `null`. Los metadatos incluyen hora, resolución, vigencia y, para IA, la versión del ensamble. La cobertura se calcula con las celdas de la grilla que intersectan cada sector. Si se recurre a una descarga GFS anterior por caída del proveedor, ambos campos se marcan como antiguos y se excluyen de las ventanas compatibles. El APK empaquetado requiere configurar un servidor HTTPS accesible para usar los modos en vivo e histórico.

`summarizeSector()` pondera medias por área aproximada de intersección celda/sector; separa cobertura total de válida. `complete()` usa >=99.99% de cobertura válida. El motor de ventanas revisa extremos espaciales, no promedios: Tmin >= límite inferior, Tmax <= superior, HRmax <= límite y Vmax <= límite. Estados: compatible, fuera de límites y no evaluable. Faltantes, vigencia o cobertura insuficiente impiden declarar compatibilidad. No interpolar huecos temporales ni tratar nulos como ceros; no convertir cinco muestras consecutivas en cinco horas garantizadas. La evaluación puede requerir 144 campos, con concurrencia limitada a dos; revisar caché/lotes con el compañero ML en integración.

## 7. Instalación y ejecución (Windows)

Python 3.11/3.12, Node 22 (validado 22.23.5), npm 10, JDK 21, Android Studio, SDK Platform 36, Platform-Tools, Command-line Tools y Build-Tools requeridas por Gradle (35/36 instaladas en el entorno original). Emulador Android disponible (original `Medium_Phone_API_37.0`; el nombre puede variar). Gradle wrapper 8.14.3; no instalar Gradle global ni usar Java 8 o 25 para este proyecto.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
npm ci
python app/senderismo.py
```

Abrir http://localhost:8000/#sar. El README general describe los datos oficiales `data/static.npz` y `data/test.npz`, además de checkpoints requeridos para inferencia. Para probar la interfaz SAR utiliza demo explícita. Si falta cartografía o pesos/datos, consultar al equipo y el README original; no descargar o modificar datasets por cuenta propia. Comprobar que `app/cartografia_senderismo/region.sqlite` es un SQLite real (no puntero Git LFS).

En otra terminal PowerShell, desde la raíz, ajustar las rutas a TU instalación:

```powershell
$env:JAVA_HOME = 'C:\ruta\a\tu\jdk-21'
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
$env:Path = "$env:JAVA_HOME\bin;$env:ANDROID_HOME\platform-tools;$env:Path"
java -version
javac -version
adb --version
& "$env:ANDROID_HOME\emulator\emulator.exe" -list-avds
# Inicia un AVD existente desde Android Studio Device Manager.
adb devices
adb -e shell getprop sys.boot_completed
.\scripts\actualizar_android.ps1 -Instalar
```

El AVD debe aparecer `device` y `sys.boot_completed` debe devolver `1`. Sin emulador ni teléfono se puede ejecutar el script sin `-Instalar` para compilar. APK: `android/app/build/outputs/apk/debug/app-debug.apk`. El script prepara recursos, sincroniza Capacitor, ejecuta Gradle y actualiza con `adb install -r` (conserva datos). Si falta permiso de ejecución de PowerShell, revisar políticas locales; no relajar permanentemente la seguridad. Si falla OneDrive/WinError 5, cerrar procesos que usan la salida, pausar sincronización temporalmente o clonar fuera de OneDrive y repetir; no sincronizar una salida parcial.

No versionar `node_modules`, `mobile-dist`, `android/app/build`, assets generados ni APK debug, claves o `.env`. Conservar lockfile, wrapper y fuentes. En instalación inicial se reportó vulnerabilidad alta transitiva de `tar` en dependencias de desarrollo, sin hallazgos al omitir dev en ese momento; revisar `npm audit`, no usar `--force` ni cambiar versiones sin comprobar la compatibilidad.

## 8. Trabajo siguiente (orden recomendado)

### A. Informes SAR

Abre **Más → Informes SAR** para elegir la misión, el sector y el equipo. En **Ventanas operativas**, el resultado de una consulta ofrece el acceso **Ver informe de esta misión**. El informe utiliza la última evaluación de la sesión cuando coinciden la misión, su revisión, la geometría del sector y los límites del equipo. Al recargar la aplicación, puedes generar un informe de la misión y sus sectores y volver a evaluar la meteorología cuando la necesites. La exportación JSON incluye las estadísticas y los metadatos de los campos evaluados.

La vista previa identifica el modo sintético, histórico o actual. Las evaluaciones actuales vencen cuando cambia la hora de referencia. Si los datos cambian después de abrir la vista previa, la app solicita revisar el informe actualizado antes de exportar.

### B. Exportación Android

En Android, **Exportar** abre el selector del sistema para elegir dónde guardar el archivo. **Compartir** abre el menú de Android con una copia en caché y acceso de lectura para la aplicación elegida. Cerrar cualquiera de los diálogos permite seguir usando la vista previa. En web se mantiene la descarga y se muestra **Compartir** cuando el navegador admite compartir ese tipo de archivo.

### C. Cierre de presentación y regresión

Android muestra la marca de montaña de la PWA en el launcher y en la pantalla de arranque. Al iniciar se abre el selector compartido de Senda y AndesSAR. El APK debug sirve para la evaluación en el emulador. En integración, revisar junto a los responsables la API real, la autenticación, la sincronización, GPS y SOS.

## 9. Definición de terminado por entrega

```powershell
node --test app/senderismo_web/sar/*.test.mjs
node --test app/test_plan_senderismo.mjs
python app/test_riesgo.py
git diff --check
```

La base 8.8 espera 57 pruebas SAR (ejecutadas anteriormente en una copia reconstruida, no se recibió el log local completo), 6 Senda y `test_riesgo: OK`. Añadir pruebas nuevas sin desactivar las existentes. Validar en navegador y emulador: crear misión ficticia, dibujar/guardar, cancelar salida sin guardar, seleccionar sector, comparar demo, editar perfil, revisar ventanas, persistencia al cerrar, tarjetas móviles y navegación de ambos perfiles. Probar también errores reales sin sustitución silenciosa. Verificar `sw.js` y actualizar versión de caché si cambian recursos. No borrar datos del usuario para solucionar caché; preferir recarga y desregistro temporal del SW.

Verificación del relevo del 2 de diciembre de 2026. Pasaron 62 pruebas SAR, 6 de Senda y `test_riesgo`. En web se creó una misión ficticia, se guardaron sectores y se generaron ambos formatos. En el emulador ARM64 con Android 16 (API 36), se inició el APK debug, se evaluaron 24 muestras sintéticas y se guardaron y abrieron el JSON y el GeoJSON con una aplicación receptora de prueba. También se verificó el regreso a la vista previa al cerrar el selector o el menú de compartir.

La prueba web de informes se ejecuta desde una carpeta con `playwright-core` instalado. Selecciona Chrome con la variable `PW_CHANNEL=chrome` y ejecuta `node --test <ruta-del-repo>/app/tests/sar-report.e2e.mjs`. La prueba usa un viewport móvil y una misión ficticia. Comprueba los archivos descargados, la correspondencia entre sector y evaluación, y la persistencia de la misión tras recargar.

Verificación de `app/fusion` sobre el código de aplicación de `319ca14`. Pasaron 64 pruebas SAR, 6 de Senda, `test_riesgo` y la prueba web de informes en Chrome. El APK debug arrancó con la marca de AndesGuard en el emulador Android 16 (API 36). Se comprobó el icono adaptativo empaquetado, el guardado en Descargas y la apertura del JSON y el GeoJSON por una app receptora local. También se verificó el regreso al informe al cancelar el guardado o cerrar el menú de compartir.

Hacer commits pequeños y revisar `git diff --cached --stat` y `git diff --cached --check`; incluir solo archivos propios. Al cerrar cada fase compartir commit, resumen, pruebas, capturas web/Android y pendientes. Nunca afirmar que pasó una prueba que no se ejecutó. No hacer merge a `main` ni tocar ramas ajenas. Entregar PR de relevo a `feature/sar`; luego coordinar integración con el equipo.
