# Módulo GPS, navegación y backend

Rama: `feature/gps-backend`. PR previsto hacia `propuesta_andesguard`.

## Estado

| Parte | Estado | Archivos |
|---|---|---|
| Seguimiento GPS en primer plano | Hecho | `app/senderismo_web/tracking/gps.mjs` |
| Navegación: distancia a la ruta, desvíos, exportación | Hecho | `app/senderismo_web/tracking/navigation.mjs` |
| Almacenamiento local y cola de envío | Hecho | `app/senderismo_web/tracking/offline.mjs` |
| Pantalla de seguimiento y página de prueba de SOS | Hecho | `tracking/seguimiento.mjs`: pestaña **Seguir** de la app (`#seguimiento/<ruta>`) y `tracking/prueba.html`; estilo en `tracking/seguimiento.css`; `tracking/sar-prueba.html` (recepción de SOS) |
| Esquema de base de datos y RLS | Hecho y aplicado en el proyecto de prueba | `supabase/migrations/` |
| Cuentas, sincronización, grupos y SOS | Hecho | `app/senderismo_web/services/` |
| Grabar ruta nueva y reutilizarla como ruta planeada | Hecho | `services/routes.mjs`, botón *Guardar como ruta* |
| Pronóstico del modelo en el lugar del SOS | Hecho y probado con la API real | `services/weather.mjs`, `tracking/sos-panel.mjs` |
| SOS recibidos en AndesSAR | Hecho y probado con la API real | `tracking/sos-panel.mjs`, ruta `#sar-sos` |
| Plan de salida, excursiones vencidas y aviso de batería | Hecho, aplicado en el proyecto y probado de punta a punta (e2e) | `supabase/migrations/20261206000000_plan_salida_y_misiones.sql`, `tracking/vuelta.mjs` |
| Contexto de Senda en el SOS y misiones ligadas al SOS | Hecho; misiones compartidas entre rescatistas (migración aplicada) | `sar/sos-context.mjs`, `services/missions.mjs`, `sar/mission-sync.mjs` |
| Ruta real: por qué sendero va cada integrante, y rutas grabadas visibles para el grupo y el rescate | Hecho y probado con PGlite y el simulador; **falta aplicar la migración en el proyecto** | `supabase/migrations/20261208000000_ruta_real.sql`, `tracking/ruta-real.mjs` |
| Cuenta única con roles, ficha para el rescate y misiones centradas en una persona | Hecho y probado con PGlite; **falta aplicar la migración en el proyecto** | `supabase/migrations/20261208010000_personas_y_misiones.sql`, `cuenta.mjs` (`#cuenta`), `services/personas.mjs` |

## Contrato de datos

Coordenadas WGS84; los objetos usan `latitude` y `longitude`; GeoJSON usa `[longitud, latitud]`.
Altitud y precisión en metros, velocidad en m/s, fechas ISO 8601 en UTC. Lo que no está disponible es `null`.

Posición (la emite `gps.mjs` y se guarda en `gps_positions`):

```json
{
  "id": "uuid generado en el dispositivo",
  "expedition_id": "uuid",
  "latitude": -9.0,
  "longitude": -77.6,
  "altitude_m": 4200,
  "accuracy_m": 12,
  "speed_mps": 1.2,
  "heading_deg": 90,
  "battery_percent": 70,
  "recorded_at": "2026-12-01T19:00:00.000Z"
}
```

`user_id` y `received_at` los pone el servidor.

Cambios respecto a la propuesta original (por confirmar con el equipo):

- `heading_deg` en posiciones: dirección del desplazamiento (0–360, 0 = norte), pedida en la tarea A.
- `battery_percent` en incidentes, pedido en la tarea E.
- `incidents.acknowledged_at` y `incidents.closed_at`: hora de atención y cierre, las pone el servidor.
- `expeditions.route_id` es texto, no uuid: puede ser un id de `rutas.json` (`laguna69`) o el uuid de una ruta de `routes`.
- `expeditions.status`: `active`, `paused` o `finished`.
- El estado `pending` de un SOS solo existe en el dispositivo. En la base de datos un incidente es `sent`, `acknowledged` o `closed`.

## API de los módulos

### `tracking/gps.mjs`

| Función | Qué hace |
|---|---|
| `startTracking(options)` | Pide permiso de ubicación y empieza a registrar. Ignorada si ya hay seguimiento. |
| `pauseTracking()` | Libera el GPS. Solo actúa si está registrando. |
| `resumeTracking()` | Vuelve a pedir lecturas. Solo actúa si está en pausa. |
| `stopTracking()` | Libera el GPS y vuelve a `idle`. |
| `getTrackingState()` | `{ status, signal, error, lastPosition }` |
| `subscribePosition(callback)` | Llama a `callback(posición)` con cada posición aceptada. Devuelve la función para cancelar. |
| `subscribeState(callback)` | Llama a `callback(estado)` con cada cambio de estado. Devuelve la función para cancelar. |

Opciones de `startTracking` (todas opcionales):

| Opción | Por defecto | |
|---|---|---|
| `expeditionId` | `null` | Se copia en cada posición. |
| `minIntervalMs` | `5000` | Como máximo una posición cada 5 s. |
| `maxAccuracyM` | `30` | Lecturas menos precisas no se registran y la señal pasa a `weak`. |
| `maxSpeedMps` | `30` | Saltos más rápidos que esto, descontando la precisión, se descartan. |
| `signalTimeoutMs` | `30000` | Sin lecturas durante este tiempo, la señal pasa a `lost`. |
| `powerSave` | `true` | Ahorro de batería: apaga el GPS cuando no hay movimiento (ver abajo). |
| `stillRadiusM` | `15` | Moverse menos que esto (o que la precisión) cuenta como estar quieto. |
| `stillAfterMs` | `120000` | Tras 2 min quieto, apaga el GPS. |
| `idleIntervalMs` | `60000` | Mientras está quieto, enciende el GPS cada minuto para comprobar si hubo movimiento. |
| `lowBatteryPercent` | `20` | Con batería igual o menor… |
| `lowBatteryIntervalMs` | `15000` | …registra como máximo una posición cada 15 s. |
| `provider` | `webProvider` | Fuente de ubicación. Para Capacitor basta otro objeto con `watch(onFix, onError) → stop` y `battery() → número o null`. |

Estados: `status` es `idle`, `tracking` o `paused`. `signal` es `ok`, `weak`, `lost` o `null`. `power` es `normal` o `idle`.

**Ahorro de batería:**

- Con `power: 'idle'` el GPS está apagado y no se marca pérdida de señal.
- Cada `idleIntervalMs` el GPS se enciende y registra una posición:
  - si sigue quieto, se vuelve a apagar;
  - si se movió, vuelve al registro continuo.
- Así, una persona detenida (por ejemplo, herida) sigue enviando una posición por minuto.
- La pantalla encendida (Wake Lock) consume más que el GPS. El ahorro real con la pantalla apagada depende de la integración nativa.

Errores (`error`):

- `permission_denied` y `unsupported` detienen el seguimiento (`status` vuelve a `idle`).
- `unavailable` y `timeout` solo marcan la señal como perdida; el seguimiento sigue.

Se descartan sin avisar: duplicados, lecturas fuera de orden, coordenadas inválidas o `0,0` y saltos imposibles.

Sin Internet: funciona igual, porque el GPS no necesita conexión.

### `tracking/navigation.mjs`

`createNavigation({ route, warnM = 50, alertM = 100, confirmReadings = 3, clearReadings = 2 })` devuelve un objeto con:

| Método | Qué hace |
|---|---|
| `update(posición)` | Añade la posición y devuelve el estado (abajo). Ignora posiciones repetidas o fuera de orden. |
| `startSegment()` | Llamar al reanudar: la pausa no suma distancia ni tiempo. |
| `getStatus()` | El último resultado de `update`. |
| `positions()` | Todas las posiciones registradas. |
| `tracks()` | Tramos `[lon, lat][][]`, listos para `downloadGpx` de `trazado.mjs`. |
| `toGeoJSON(nombre)` | Feature con un MultiLineString y propiedades de distancia y tiempo. |
| `toRoute(nombre)` | Ruta nueva `{ id, name, track, distance (km), minutes }`, con los campos que usa `rutas.json`. |

Sobre los resultados:

- `route` es una lista `[lon, lat]`, como `ruta.track`. Sin ruta, los campos de la ruta son `null`.
- El estado tiene:
  - `distanceM` y `elapsedS`: lo recorrido, sin contar las pausas;
  - `offRouteM`: distancia al punto más cercano de la ruta;
  - `deviation` y `deviatedSince`: el estado del desvío y desde cuándo;
  - `routeLengthM`, `alongM` y `remainingM`: largo de la ruta, cuánto se avanzó y cuánto falta;
  - `backToRoute`: `{ distanceM, bearingDeg, point }`, la distancia, el rumbo y el punto para volver.
- `deviation` puede ser `none`, `warning` o `alert`:
  - Sube de nivel tras `confirmReadings` lecturas seguidas y descuenta la precisión: a 70 m de la ruta con ±40 m no se considera desvío.
  - Vuelve a `none` solo tras `clearReadings` lecturas seguidas a menos de `warnM`. Así el aviso no parpadea con el ruido del GPS.

Los umbrales son preliminares y no están validados como umbrales de seguridad.

También exporta:

- `nearestOnTrack([lon, lat], track)`: el punto más cercano de la ruta;
- `distanceToTrack([lon, lat], track)`: la distancia en metros a ese punto;
- `bearing(a, b)`: el rumbo en grados;
- `compass(grados)`: el rumbo en palabras (`'norte'`, `'noreste'`…).

`prueba.html` muestra el estado en una tarjeta de color (verde en el sendero, ámbar ante un posible desvío, rojo fuera del sendero) con el dato principal: lo que falta o hacia dónde volver. Dibuja una línea punteada roja hacia la ruta y hace vibrar el teléfono cuando empieza o empeora un desvío (Safari en iPhone no vibra). Los demás datos están en el desplegable *Datos del GPS*.

### `tracking/offline.mjs` (IndexedDB `senda-tracking`)

| Función | Qué hace |
|---|---|
| `saveExpedition(excursión)` | Guarda o reemplaza la excursión. |
| `getActiveExpedition()` | Devuelve la excursión no finalizada más reciente, o `null`. Sirve para retomarla al reabrir la app. |
| `savePosition(posición)` | Guarda la posición como pendiente de envío. Devuelve `false` si ese `id` ya existía, sin tocar su estado. |
| `listPositions(expeditionId)` | Posiciones de una excursión en orden cronológico. |
| `pendingPositions(límite = 100)` | Pendientes de envío en orden cronológico. |
| `syncPending(send, lote = 100)` | Llama a `await send(lote)` por lotes y marca como enviadas las que el servidor confirmó. Devuelve cuántas envió. |
| `watchConnectivity(callback)` | Llama a `callback(enLínea)` al inicio y en cada cambio. Devuelve la función para cancelar. |
| `autoSync(send, { intervalMs, onResult })` | Sincroniza al recuperar la conexión y cada 30 s mientras haya red. Devuelve la función para detener. |

Detalles de la sincronización:

- Si `send` rechaza, las posiciones siguen pendientes y la promesa de `syncPending` rechaza con ese error.
- Si se llama a `syncPending` mientras otra sincronización está en curso, devuelve esa misma promesa.
- El servidor debe ignorar ids repetidos (`on conflict do nothing`), porque si la app se cierra a mitad de un envío, el lote se reenvía.

`navigator.onLine` solo indica que hay red. El envío exitoso es la única prueba de que el servidor la recibió.

### `services/` (Supabase)

Requisitos:

- La página debe cargar `<script src="…/vendor/supabase.js">` antes de los módulos.
- Debe existir `services/config.mjs`, una copia de `config.example.mjs` con los datos del proyecto. Está en `.gitignore`.
- Todas las funciones rechazan con el error de Supabase. Sin sesión, las escrituras fallan por RLS.

`auth.mjs`:

| Función | Qué hace |
|---|---|
| `signUp(correo, contraseña, nombre)` | Crea la cuenta como senderista. Con *Confirm email* desactivado queda con la sesión iniciada. |
| `signIn(correo, contraseña)` | Inicia sesión. |
| `signOut()` | Cierra la sesión. |
| `currentUser()` | Devuelve el usuario de la sesión guardada, o `null`. Funciona sin conexión. |
| `getProfile()` | Devuelve `{ id, display_name, role, created_at }`, o `null` sin sesión. |
| `onAuthChange(callback)` | Llama a `callback(usuario o null)` en cada cambio de sesión. Devuelve la función para cancelar. |

`expeditions.mjs`:

| Función | Qué hace |
|---|---|
| `createExpedition(excursión)` | Crea la excursión en el servidor si no existe y le copia `status` y `ended_at`. Se puede repetir sin duplicar. |
| `joinExpedition({ expeditionId, sharing = true })` | Une al usuario a la excursión y la devuelve. Falla si el id no existe. |
| `setSharing(expeditionId, activado)` | Activa o desactiva compartir la propia ubicación con el grupo. |
| `listMembers(expeditionId)` | `[{ user_id, sharing_enabled, joined_at, profile: { display_name } }]` |
| `listGroupPositions(expeditionId)` | Última posición visible de cada integrante. |
| `subscribeGroupPositions(expeditionId, callback)` | Llama a `callback(posición)` con cada posición nueva del grupo, en tiempo real. Devuelve la función para cancelar. |

`incidents.mjs` (SOS):

| Función | Qué hace |
|---|---|
| `createIncident({ expeditionId, reason, position })` | Guarda el SOS en el dispositivo como `pending` y lo envía. Devuelve el SOS con `status: 'sent'` si el servidor lo confirmó, o `'pending'` con `last_error` si no. Nunca marca `sent` sin confirmación. |
| `retryPendingIncidents()` | Reintenta los SOS pendientes. `startSync` lo llama solo. |
| `listIncidents({ openOnly })` | Incidentes visibles del más reciente al más antiguo, con `reporter.display_name`. Un rescatista ve todos. |
| `subscribeIncidents(callback)` | Llama a `callback(incidente, 'INSERT' o 'UPDATE')` en tiempo real. Devuelve la función para cancelar. |
| `acknowledgeIncident(id)` | Rescatista: pasa de `sent` a `acknowledged` y se asigna el incidente. Falla si no es rescatista o si el estado ya cambió. |
| `closeIncident(id)` | Rescatista: pasa a `closed`. |

`routes.mjs` (requiere conexión; la trayectoria sigue en el dispositivo y se puede guardar después):

| Función | Qué hace |
|---|---|
| `saveRoute(navigation.toRoute(nombre))` | Guarda la trayectoria como LineString en `routes` y devuelve la fila. |
| `listRoutes()` | Rutas propias, de la más reciente a la más antigua, con el formato de `rutas.json` (`{ id, name, track }`). |

`weather.mjs` (API meteorológica de `feature/weather-ai`, ver `docs/WEATHER_API.md`; no usa Supabase):

| Función | Qué hace |
|---|---|
| `forecastAt({ latitude, longitude }, horas = 12)` | Consulta `POST /api/meteo/puntos` en modo `vivo` y devuelve `summarize(respuesta)`. Si el servidor no tiene la API o responde con error, lanza un `Error` con un mensaje para mostrar. |
| `summarize(respuesta)` | `{ source, modelVersion, stale, notice, cellElevationM, hours, now, coldest, windiest, warnings }`. `now`, `coldest` y `windiest` son `{ time, temperatureC, humidityPct, windKmh }`: la hora actual, la de menor temperatura y la de más viento. `source` es `'ia'` (modelo de 3 km), `'gfs'` (fuera de la zona del modelo) o `null` (sin datos). |

`tracking/sos-panel.mjs` (panel del rescatista):

| Función | Qué hace |
|---|---|
| `mountSosPanel(contenedor, { baseLayer, bounds })` | Monta en el contenedor la cuenta, el mapa y la lista de SOS en tiempo real, con *Atender*, *Cerrar* y *Seguir al grupo*. Carga `vendor/supabase.js` y los servicios al montarse; sin `services/config.mjs` muestra un aviso. Devuelve la función que lo desmonta: cancela el tiempo real y quita el mapa. |

- Cada SOS abierto con ubicación muestra el pronóstico de las próximas 12 h en ese lugar. Se pide una sola vez por incidente.
- Mapa: círculos llenos con borde blanco y una leyenda debajo (`MARKS`): rojo SOS sin atender, naranja atendido, violeta excursión vencida, azul integrante del grupo y gris cerrado. El borde de cada ficha usa el mismo color.
- Cada ficha muestra el estado, la persona y las acciones. La ubicación, el contexto de Senda, la ficha para el rescate y el pronóstico quedan plegados en *Ver más información*, y siguen abiertos aunque la lista se vuelva a dibujar.
- Lo usan AndesSAR (`#sar-sos`, con el mapa satelital de la región) y `tracking/sar-prueba.html`.

`sync.mjs`:

| Función | Qué hace |
|---|---|
| `syncPositions(posiciones)` | El `send` de `syncPending` y `autoSync`. Crea antes la excursión en el servidor si hace falta. Las posiciones sin `expedition_id` no se envían y salen de la cola. |
| `startSync({ onResult, intervalMs = 15000 })` | Envía posiciones y SOS pendientes al recuperar la conexión y cada 15 s. Devuelve la función para detener. |

## Supabase

### Crear el proyecto

1. Entra en [supabase.com](https://supabase.com) → **Start your project** e inicia sesión con GitHub.
2. Crea una organización (plan Free) y un proyecto:
   - Región **South America (São Paulo)**, la más cercana a Perú.
   - Guarda la contraseña de la base de datos en un gestor de contraseñas. No la subas al repo.
3. Aplica el esquema: **SQL Editor** → **New query**. Pega y ejecuta (**Run**) cada archivo de `supabase/migrations/` en orden de nombre, uno por consulta.
   - Con la CLI de Supabase: `supabase link --project-ref <ref>` y luego `supabase db push`.
4. **Authentication → Sign In / Providers**: deja activo **Email**. Para pruebas puedes desactivar **Confirm email**.
5. Las claves que usa la app están en **Project Settings → API Keys**: la **Project URL** y la clave pública (*anon* o *publishable*). Esa clave puede ir en el navegador, porque los permisos los imponen las políticas RLS.

Nunca pongas la clave `service_role` (o *secret*) en la app ni en el repo.

### Asignar el rol rescatista

Los usuarios nuevos son senderistas. Un usuario no puede cambiar su propio rol: la columna `role` no tiene permiso de escritura para la app.

Para asignar un rescatista, ejecuta en el **SQL Editor**:

```sql
update public.profiles set role = 'rescuer'
where id = (select id from auth.users where email = 'rescatista@ejemplo.pe');
```

### Permisos (RLS)

| Quién | Puede ver | Puede escribir |
|---|---|---|
| Cualquier usuario | Su perfil, sus rutas, sus excursiones, sus posiciones y sus SOS. | Su nombre, sus rutas, sus excursiones, sus posiciones y SOS en excursiones donde participa. |
| Integrante de una excursión | Los integrantes, los SOS del grupo y las posiciones de quienes activaron `sharing_enabled`. | Su `sharing_enabled`; puede salir del grupo. |
| Dueño de la excursión | Lo mismo que un integrante. | Estado y fin de la excursión; puede expulsar integrantes. |
| Rescatista | Todos los SOS, incluido el historial. Mientras la excursión necesita rescate (SOS abierto o **vencida**): la excursión, los integrantes, las posiciones de quienes comparten y las de quien pidió ayuda. Todas las misiones. | `status` y `assigned_operator_id` de los incidentes. Misiones: crear, editar y borrar. |
| Sin sesión | Nada. | Nada. |

Otras reglas que impone la base de datos:

- **Sin falsificaciones:**
  - El servidor pone `received_at`, `acknowledged_at` y `closed_at`.
  - Nadie registra posiciones ni SOS a nombre de otro usuario.
  - Un SOS siempre se crea como `sent`.
- **Unirse a una excursión** requiere conocer su `id`. El id funciona como invitación: compártelo solo con el grupo.
- **Tiempo real:** `incidents` y `gps_positions` están en la publicación `supabase_realtime`, y Realtime aplica las mismas políticas.

### Plan de salida y excursiones vencidas (migración `20261206000000`)

- **Plan de salida:** al empezar el seguimiento, Senda sube con la excursión `plan` (ruta, variante, ritmo, forma de llegar y minutos de cada parte) y `expected_return_at` (vuelta prevista al inicio del sendero, calculada con «Tu día»). Se calcula en `tracking/vuelta.mjs`; el ritmo y la forma de llegar llegan en la URL desde la ficha (`#seguimiento/laguna69?ritmo=normal&opcion=0`).
- **Último contacto:** el servidor pone `last_contact_at` cada vez que llega una posición, un SOS o un cambio del plan. Nadie lo puede escribir a mano.
- **Aviso adelantado de batería:** si el ritmo de descarga indica que el teléfono se apagará antes de la vuelta prevista, Senda sube `expected_contact_at` con esa hora mientras todavía hay señal.
- **Vencida (`public.is_overdue`):** excursión no finalizada con `expected_return_at` + 1 h ya pasada, o con `expected_contact_at` + 1 h pasada sin contacto posterior. Se evalúa en cada consulta, sin tareas programadas. Si el senderista olvida finalizar, también se verá como vencida.
- **Misiones (`public.missions`):** solo rescatistas. Ligadas a `incident_id`, `expedition_id` y `route_id`; como máximo una por SOS (índice único). La app las guarda también en el dispositivo y las sincroniza (`sar/mission-sync.mjs`).
- **Sin la migración** la app sigue funcionando como antes: las excursiones se crean sin plan, no aparecen vencidas y las misiones quedan solo en el dispositivo (`services/expeditions.mjs` detecta las columnas faltantes).

### Ruta real (migración `20261208000000`)

- **Ruta elegida y ruta real:** `expeditions.route_id` es la ruta que se eligió al empezar. Cada integrante es libre de tomar otra, así que el teléfono (`tracking/ruta-real.mjs`) compara cada posición con todos los senderos y, tras 3 lecturas seguidas, informa en **su** fila de `expedition_members`: `current_route_id` (sendero por el que va o el último que pisó), `route_status` (`approach` camino al inicio · `on_planned` · `on_other` · `off_trail`), `route_status_since` y `route_log` (últimos 30 cambios, sin coordenadas).
- **En el teléfono:** si toma otra variante, la navegación pasa a medir el desvío contra ese sendero (`createNavigation().setRoute`) y deja de avisar «Fuera del sendero». Camino al inicio (Huaraz, la van) tampoco cuenta como desvío. Solo se informa al servidor si la persona comparte su ubicación.
- **En AndesSAR:** el contexto del SOS dice qué ruta eligió, por cuál va y desde cuándo, con sus últimos cambios. La zona de búsqueda y la misión usan el sendero real (`searchRoute` en `sar/sos-context.mjs`).
- **Rutas grabadas:** antes solo las veía su autor, así que una excursión por una ruta grabada llegaba a AndesSAR sin trazado. Ahora las ve también el grupo de una excursión que la usa y el rescatista mientras esa excursión necesita rescate (`public.route_shared_with_me`). Editarlas sigue siendo solo del autor.
- **Último contacto:** un cambio de ruta también actualiza `expeditions.last_contact_at`. `expedition_members` entra en `supabase_realtime`.
- **Sin la migración** la app sigue funcionando: el teléfono detecta la ruta real y guía por ella, pero no la informa (`services/expeditions.mjs` detecta las columnas faltantes).

### Personas y misiones (migración `20261208010000`)

- **Una cuenta para toda la app:** Senda y AndesSAR usan la misma sesión (`#cuenta`, a la que se llega desde Más en las dos secciones y desde la elección de perfil). El rol de `profiles` decide qué se ve: `hiker` (senderista) o `rescuer` (rescatista). El rol rescatista se sigue asignando solo con el SQL de *Asignar el rol rescatista*: si cualquiera pudiera elegirlo, vería las posiciones de quien pide ayuda.
- **Ficha para el rescate (`public.emergency_info`):** teléfono, contacto de emergencia, grupo sanguíneo, experiencia y notas de salud (hasta 300 caracteres). Todo es opcional. La edita solo su dueño en `#cuenta`. Un rescatista la ve solo mientras esa persona está en una excursión que necesita rescate (`public.in_rescue`), igual que sus posiciones. El panel de SOS la muestra bajo el contexto de Senda; **no se copia a la misión**, porque la misión queda después del rescate.
- **Misiones centradas en una persona:** `missions.subject_user_id` es a quién se busca (quien envió el SOS o el dueño de la excursión vencida) y `missions.assigned_to` el rescatista a cargo (por defecto quien la crea; un trigger impide dejarla a cargo de alguien que no sea rescatista). El nombre por defecto es «persona · ruta · a cargo de rescatista» (`missionTitle` en `sar/sos-context.mjs`). Las tarjetas de misión muestran a quién se busca y quién la lleva.
- **Iniciar sesión es obligatorio:** sin sesión, `app.js` solo muestra la pantalla de entrada (`mountLogin` en `cuenta.mjs`); al entrar o salir se vuelve a dibujar. La sesión queda guardada, así que en la montaña la app abre sin conexión. Sin `services/config.mjs` la app funciona sin cuentas, como antes. El formulario dice qué pasó en cada caso (cuenta creada, revisa tu correo, contraseña incorrecta…).
- **Google:** el botón *Continuar con Google* aparece solo si el proveedor está activado (lo lee de `/auth/v1/settings`) y no en la app Android, porque Google no deja iniciar sesión dentro de un WebView. Para activarlo: en Google Cloud Console crea un cliente OAuth de tipo *Aplicación web* con la URI de redirección `https://<proyecto>.supabase.co/auth/v1/callback`, y pega su Client ID y Client Secret en Supabase → Authentication → Sign In / Providers → Google. La app vuelve a la dirección desde la que se abrió; debe estar en Authentication → URL Configuration (están `http://localhost:8010/**` y `http://localhost:8000/**`). El cliente usa el flujo PKCE (`services/supabase.mjs`): la sesión vuelve como `?code=` y no choca con el `#` del enrutador.
- **Sin la migración** la app sigue funcionando: `#cuenta` no muestra la ficha y las misiones se comparten sin persona ni responsable (`services/personas.mjs` y `services/missions.mjs` detectan la tabla y las columnas faltantes).

### Esquema completo

```mermaid
erDiagram
  profiles ||--o{ expeditions : "owner_id"
  profiles ||--o{ routes : "owner_id (rutas grabadas)"
  expeditions ||--|{ expedition_members : "grupo: comparte ubicación, ruta real"
  profiles ||--o{ expedition_members : "user_id"
  expeditions ||--o{ gps_positions : "expedition_id + user_id"
  expeditions ||--o{ incidents : "SOS"
  incidents |o--o| missions : "una misión por SOS"
  expeditions |o--o{ missions : "expedition_id"
  profiles ||--o| emergency_info : "ficha para el rescate"
  profiles |o--o{ missions : "subject_user_id (a quién se busca)"
  profiles |o--o{ missions : "assigned_to (rescatista a cargo)"
```

- `route_id` (en `expeditions` y `missions`) y `current_route_id` (en `expedition_members`) son texto: un id de `rutas.json` (estático, en la app) o el uuid de una fila de `routes`.
- Los ids de excursiones, posiciones y SOS se generan en el teléfono, para crearlos sin conexión y reenviarlos sin duplicar.
- El rescatista solo ve una excursión, su grupo, sus posiciones y su ruta grabada mientras tiene un SOS abierto o está vencida (`public.needs_rescue`).

Por confirmar con el equipo: si el rescatista debe ver todos los SOS o solo los asignados, y si el acceso a las posiciones debe terminar al cerrar el SOS (así está implementado).

## Cómo probar

**Datos de demostración:** `supabase/seed_demo.sql` crea en el proyecto personas ficticias (correos `@demo.andesguard.invalid`, sin contraseña) con excursiones sobre los senderos reales y horas relativas al momento en que se ejecuta: dos que van bien (Laguna 69 y un grupo en Churup), un SOS sin atender (Laguna 69, con ficha para el rescate), un SOS atendido de alguien que tomó otra variante de Churup (con su misión a cargo de una brigada ficticia), una excursión vencida en Pastoruri y otra vencida por aviso de batería en Wilcacocha, más un SOS ya cerrado. Se pega en el editor SQL de Supabase después de aplicar todas las migraciones; se puede repetir y su primer bloque la borra. `supabase/tests/seed_demo.test.mjs` lo comprueba en PGlite.

**Lógica del GPS y de navegación (Node 22):**

```sh
node --test "app/tests/tracking/*.test.mjs"
```

**Servidor local:** `node app/tests/serve.mjs` sirve `app/` en `http://127.0.0.1:8000`. Las páginas quedan en `/senderismo_web/tracking/prueba.html` y `/senderismo_web/tracking/sar-prueba.html`.

En Windows no sirve `python -m http.server`: entrega los `.mjs` como `text/plain` y el navegador no los carga.

**Almacenamiento local:** abre `/tests/tracking/offline.test.html`. Debe mostrar `PASS`.

**Pruebas automáticas en navegador (Playwright):** viven en `app/tests/tracking/e2e/`. Abren Microsoft Edge sin ventana y levantan su propio servidor. Playwright no es dependencia del proyecto:

```powershell
mkdir C:\pw; cd C:\pw; npm init -y; npm install playwright-core
node --test "<repo>/app/tests/tracking/e2e/local.e2e.mjs"
```

- `local.e2e.mjs`: IndexedDB y la página de seguimiento con el GPS del navegador. Cubre desvío, pausa, recuperación y GPX.
- `supabase.e2e.mjs`: tres dispositivos contra el proyecto de `services/config.mjs`. Cubre grupo en tiempo real, SOS enviado, recibido, atendido y cerrado, y una ruta grabada.
  - Necesita tres cuentas con la misma contraseña, una de ellas rescatista.
  - Sin estas variables, la prueba se omite:

    ```powershell
    $env:E2E_HIKER_A='a@…'; $env:E2E_HIKER_B='b@…'; $env:E2E_RESCUER='r@…'; $env:E2E_PASSWORD='…'
    node --test "<repo>/app/tests/tracking/e2e/supabase.e2e.mjs"
    ```
- Opciones: `PW_CHANNEL=chrome` usa Chrome; `HEADED=1` muestra la ventana.

**Pronóstico en el lugar del SOS:**
- La API meteorológica solo existe en el servidor de Python: `python app/senderismo.py`, con `data/static.npz` de Kaggle.
- Con `serve.mjs`, el recuadro del pronóstico dice *no disponible*.
- En Windows funciona sin pasos extra desde los arreglos de UTF-8, saltos de línea (`.gitattributes`) y tipo de `.mjs`.
  - Si clonaste el repo antes de `.gitattributes`, vuelve a extraer los archivos con sha256 fijado. Si no, el modelo no se activa:
    en PowerShell, `git checkout-index -f -- $(git ls-files models 'modelo*.py')`.
- `supabase.e2e.mjs` contesta la consulta con una respuesta real documentada en `docs/WEATHER_API.md` (`app/tests/tracking/fixtures/meteo-puntos.json`). Así comprueba lo que ve el rescatista.

**Base de datos y permisos:** `supabase/tests/rls.test.mjs` corre la migración en PGlite, un Postgres embebido, sin Supabase ni Docker. Las instrucciones están al inicio del archivo.

**Página de prueba:** `app/senderismo_web/tracking/prueba.html`. El GPS del navegador solo funciona con HTTPS o en `localhost`.

**Comunicación entre dispositivos:** sirven dos navegadores distintos, o una ventana normal y otra InPrivate o de incógnito, porque cada una guarda su propia sesión.

1. En la primera ventana crea una cuenta en `prueba.html`, pulsa Iniciar y copia el código del grupo.
2. En la segunda ventana crea otra cuenta, pulsa **Unirme a un grupo** y pega el código. En unos 15 s cada una ve a la otra en el mapa (punto morado).
3. Pulsa el botón rojo **SOS** en la primera, elige el motivo y confirma. La tarjeta *Tu SOS* debe decir *Enviado*.
4. En `sar-prueba.html`, con una cuenta rescatista, el SOS aparece sin recargar. Pulsa **Atender** y la primera ventana pasa a *Atendido*.

- **Sin celular:**
  - abre `prueba.html?simular`: la página recorre la ruta sola, y una casilla simula un desvío;
  - o en Chrome/Edge abre DevTools → ⋮ → More tools → **Sensors** → Location y escribe coordenadas.
- **Android:** conéctalo por USB. En Chrome de la PC abre `chrome://inspect/#devices` → **Port forwarding** → `8000 → localhost:8000`. En el celular abre `http://localhost:8000/senderismo_web/tracking/prueba.html`.
- **iPhone (o Android sin cable):** necesitas una dirección HTTPS:
  - el reenvío de puertos de VS Code (panel **Ports** → Forward a Port → visibilidad Public);
  - o `cloudflared tunnel --url http://localhost:8000`.

  Safari no da el nivel de batería.

## Evidencia: prueba entre dispositivos (2 de diciembre de 2026)

Se hizo contra el proyecto de Supabase de prueba, con tres navegadores Edge independientes que actuaron como tres dispositivos, y ubicaciones simuladas por el navegador.

| Paso | Resultado |
|---|---|
| A (senderista) inicia una excursión en Laguna 69 | Posiciones registradas y enviadas al servidor |
| B (senderista) se une con el id de la excursión | Unido; registra y envía sus posiciones |
| Seguimiento del grupo | A ve a B y B ve a A en el mapa, en tiempo real |
| A pulsa SOS (motivo: Lesión) | Pasa de *Pendiente* a *Enviado* cuando el servidor confirma |
| R (rescatista) con `sar-prueba.html` abierto | Recibe el SOS sin recargar, con nombre, motivo, ubicación ±10 m y batería |
| R ve el pronóstico en el lugar del SOS (3 de diciembre, servidor de `feature/weather-ai` con el modelo `r13-796695d7915f` y GFS en vivo) | «modelo de 3 km, celda a 4254 m · Ahora: 4 °C · viento 10 km/h · humedad 48 % · Mínima: 3 °C a las 05:00» |
| R en AndesSAR (`#sar-sos`), con la rama de integración y el servidor real (3 de diciembre) | Recibe el SOS con el pronóstico en vivo, sigue al grupo y lo cierra. La capa meteorológica de AndesSAR también funciona: modelo y GFS en vivo y ejemplo histórico. |
| R pulsa *Seguir al grupo* | Ve las posiciones de A y B |
| R pulsa *Atender* y luego *Cerrar* | A ve *Atendido* y después *Cerrado* sin recargar |
| R con rol de senderista (antes de asignarle el rol) | No ve el SOS de otra excursión |
| Inserción sin sesión | Rechazada por RLS |

## Integración con la app

- **`sw.js`:** guarda para uso sin conexión:
  - los módulos de `tracking/`, incluido el panel de SOS;
  - `services/*.mjs`;
  - `vendor/supabase.js`: supabase-js 2.120.0, con licencia en `vendor/SUPABASE-LICENSE`.
  - `mapa-base.mjs` (`coverMap`): el satélite o las celdas llenan el mapa de Seguir y los demás mapas Leaflet, sin fondo gris alrededor (caché `senda-andesguard-fusion-v21`). El mapa de SOS de AndesSAR también, con la forma de la zona (4/5) y un recuadro que crece para incluir cada SOS, excursión vencida e integrante, así un SOS fuera de la zona sigue a la vista (caché `v22`). Un mapa con `coverMap` necesita `zoomSnap` fraccionario (`.25`): con el 1 por omisión casi nunca llena.
- **Senda:** el seguimiento es la pestaña **Seguir** (`#seguimiento/<ruta>?ritmo=&opcion=`), a la que llevan la ficha de cada ruta y *Cómo llegar y tu día*. La excursión vive en `tracking/seguimiento.mjs` y no en la pantalla: al cambiar de pestaña el GPS sigue registrando, y la pestaña muestra un punto mientras hay una en curso. `tracking/prueba.html` es la misma pantalla con el formulario de cuenta incluido (la usan las pruebas e2e).
- **Barras de navegación (5 pestañas como máximo):** Senda tiene Inicio, Planear, Clima, Seguir y Más (Rutas, Modelo, GFS y modelo y Expediciones están en Más). AndesSAR tiene Inicio, SOS, Misiones, Mapa y Más (Meteo está en Más). Con sesión, el rol elige la sección sin pasar por `#perfiles`: el rescatista entra a AndesSAR y el senderista a Senda, y ninguno puede abrir las pantallas de la otra (`#cuenta` es de las dos). Al salir y entrar con otra cuenta se vuelve a leer el rol.
- **AndesSAR:** la ruta `#sar-sos` muestra el panel, con su pestaña SOS y un acceso desde el inicio de AndesSAR.
  - Cada SOS abierto y cada excursión vencida muestran el contexto de Senda: ruta y variante, km recorridos, distancia al sendero, plan y vuelta prevista, último contacto, acceso en vehículo más cercano (`caminos.json`) y tramo más expuesto según el modelo (`/api/pronostico/<ruta>`).
  - *Crear misión* precarga tipo (por el motivo), última posición, descripción y una zona de búsqueda de 3 × 3 sectores alrededor del tramo de sendero (±2 km, 500 m de margen), y abre el mapa operativo. Si la misión ya existe, el botón dice *Abrir misión*.

## Limitaciones conocidas

- **Pantalla apagada:** el GPS web no registra con la pantalla apagada ni en segundo plano. La página pide mantener la pantalla encendida (Wake Lock), pero el seguimiento continuo necesita la integración nativa (Capacitor).
- **Excursión recuperada:** al reabrir la app, el recorrido se reconstruye como un solo tramo; las pausas anteriores al cierre se cuentan como tiempo caminado.
- **GPX exportado:** reutiliza `exportGpx` de `trazado.mjs`, así que no incluye hora ni altitud.
- **Almacenamiento local:** las posiciones ya enviadas no se borran del dispositivo.
- **Batería:** no disponible en Safari ni en Firefox.
- **Invitaciones:** unirse a una excursión solo requiere su id. No hay códigos de invitación con caducidad.
- **SOS:** comunicación interna del prototipo. No es una integración con los servicios de emergencia de Perú.
- **Rutas grabadas:** solo las ve su autor. Quien se une a una excursión que sigue una ruta grabada por otro no ve la ruta planeada.
- **Cancelar un SOS:** quien lo envía no puede cancelarlo; solo un rescatista lo cierra.
- **Pronóstico en el lugar del SOS:**
  - Es el promedio de una celda de unos 3 × 3 km, no el dato exacto del punto. En la montaña, la altura de la celda puede diferir cientos de metros de la del SOS; por eso se muestra.
  - Incluye solo temperatura, humedad y viento; no hay lluvia ni rachas.
- **Sin `config.mjs`:** `prueba.html` funciona solo en el dispositivo y oculta las funciones en línea.
