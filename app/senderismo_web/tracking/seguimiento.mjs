// Seguimiento GPS de Senda: la pestaña #seguimiento de la app y tracking/prueba.html.
// La excursión vive en este módulo y no en la pantalla: al cambiar de pestaña el GPS sigue registrando, guarda las
// posiciones, detecta por qué sendero va y avisa a AndesSAR. mountTracking solo dibuja y se desmonta al salir.
import {
  startTracking, pauseTracking, resumeTracking, stopTracking, getTrackingState, subscribePosition, subscribeState,
} from './gps.mjs'
import { createNavigation, compass } from './navigation.mjs'
import { createRouteMatcher, ROUTE_STATUS } from './ruta-real.mjs'
import {
  saveExpedition, getActiveExpedition, savePosition, listPositions, pendingPositions, watchConnectivity,
  saveIncident, listLocalIncidents,
} from './offline.mjs'
import { mountAccount } from './tracking-ui.mjs'
import { exportGpx } from '../trazado.mjs'
import { exportAppFile, exportMessages } from '../sar/export-file.mjs'
import { returnPlan, batteryForecast, batteryNotice, RETURN_GRACE_MIN } from './vuelta.mjs'
import { metresBetween } from '../acceso.mjs'
import { loadServices } from '../services/cargar.mjs'
import { coverMap } from '../mapa-base.mjs'

const asset = path => new URL(`../${path}`, import.meta.url).href
const REGION = [[-10.02, -77.96], [-8.87, -77.04]]  // ponytail: el recuadro de region.json, como en acceso.mjs
const LABELS = {
  idle: 'detenido', tracking: 'registrando', paused: 'en pausa', active: 'activa', finished: 'finalizada',
  ok: 'buena', weak: 'débil (precisión peor que 30 m)', lost: 'perdida',
  permission_denied: 'permiso de ubicación denegado', unsupported: 'el navegador no tiene geolocalización',
  unavailable: 'posición no disponible', timeout: 'tiempo de espera agotado',
  none: 'en el sendero', warning: 'advertencia: posible desvío', alert: 'alerta: fuera del sendero',
}
const SOS_LABELS = {
  pending: 'Guardado en el teléfono. Se enviará cuando haya señal.',
  sent: 'Enviado. Esperando a un rescatista.',
  acknowledged: 'Atendido: un rescatista lo recibió.',
  closed: 'Cerrado.',
}
const SOS_STEPS = ['sent', 'acknowledged', 'closed']
const SIGNAL = { ok: 'GPS bueno', weak: 'GPS débil', lost: 'Sin señal GPS' }
const label = value => LABELS[value] ?? value ?? '—'
const clock = seconds => new Date(seconds * 1000).toISOString().slice(11, 19)
const km = metres => (metres / 1000).toFixed(2)
const km1 = metres => (metres / 1000).toFixed(1)
const fixed = (value, digits, unit) => value === null || value === undefined ? '—' : `${value.toFixed(digits)} ${unit}`
const hhmm = value => new Date(value).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' })
const latLngs = track => track.map(([lon, lat]) => [lat, lon])
const routeName = r => r ? (r.wayName ? `${r.name} · ${r.wayName}` : r.name) : '—'
// Camino al inicio (Huaraz, la van): sin haber pisado el sendero y a más de 150 m de su inicio, un «desvío» no
// significa nada. Cerca del inicio sí cuenta, aunque el sendero todavía no se haya confirmado.
const START_ZONE_M = 150  // igual que AT_START_M en acceso.mjs

// Estado de la excursión: uno por app ----------------------------------------------------------------------
const S = {
  routes: [], access: null, services: null, me: null, params: new URLSearchParams(), simulate: false, simulateRoute: null,
  route: null,                       // ruta elegida (antes de empezar, la seleccionada)
  expedition: null, nav: createNavigation(),
  matcher: null, following: null,    // por dónde va de verdad (ruta-real.mjs) y el sendero con el que se mide el desvío
  online: navigator.onLine, pending: 0, lastSync: null, sos: null, notice: '', hasInfo: null,
  group: new Map(),                  // user_id → { name, position }
  wayBack: null, lastDeviation: 'none', sharing: true, shift: false, batterySamples: [], wakeLock: null,
  stopGroup: null, stopIncidents: null, routesVersion: 0,
}
const listeners = new Set(), toasts = new Set()
const emit = () => listeners.forEach(listener => listener())
const toast = text => toasts.forEach(show => show(text))
const say = text => { S.notice = text; emit() }
export const onTrackingChange = listener => { listeners.add(listener); return () => listeners.delete(listener) }
export const trackingActive = () => Boolean(S.expedition && S.expedition.status !== 'finished')

const routeById = id => S.routes.find(r => r.id === id) ?? null
function chooseRoute(id) {
  S.route = routeById(id)
  emit()
}

// Ruta real: la persona elige una ruta al empezar, pero puede tomar otra. Entonces se la guía por el sendero que
// pisa, se marca en el mapa y se informa (si comparte su ubicación) para que AndesSAR busque en el sendero correcto.
function follow(id) {
  const target = routeById(id)
  if (!target || id === S.following) return
  S.following = id
  S.nav.setRoute(target.track)
}
// Vuelve a calcular todo desde las posiciones guardadas (al recuperar la excursión o al llegar las rutas grabadas).
function replay(positions) {
  S.nav = createNavigation({ route: S.route?.track })
  S.matcher = createRouteMatcher({ routes: S.routes, plannedId: S.route?.id ?? null })
  S.following = S.route?.id ?? null
  for (const position of positions) {
    const match = S.matcher.update(position)
    if (match.changed) follow(match.routeId)
    S.nav.update(position)
  }
}
const onTheWay = p => S.matcher?.get().status === 'approach' && Boolean(S.route && p) &&
  metresBetween([p.longitude, p.latitude], S.route.track[0]) > START_ZONE_M
const routeFields = ({ status, routeId, since, log }) =>
  ({ route_status: status, current_route_id: routeId, route_status_since: since, route_log: log })
async function onRouteChange(match) {
  await setExpedition(routeFields(match))
  if (match.status === 'on_other') {
    navigator.vibrate?.(250)
    toast(S.route ? `Vas por ${routeName(routeById(match.routeId))}, no por la que elegiste. Te guiamos por este sendero.`
      : `Vas por ${routeName(routeById(match.routeId))}. Te guiamos por este sendero.`)
  } else if (match.status === 'on_planned' && match.log.length > 1) toast('De vuelta en la ruta que elegiste')
}

// Proveedor simulado (?simular): recorre la ruta con una lectura cada 5,5 s y una batería que se descarga rápido.
// ?simular=churup-mirador recorre esa ruta aunque se haya elegido otra, para ver cómo se detecta el cambio.
let simulatedBattery = 40
const simulator = {
  battery: () => simulatedBattery,
  watch(onFix) {
    const track = routeById(S.simulateRoute)?.track ?? S.route?.track ?? [[-77.6, -9.0], [-77.6, -9.01]]
    let i = 0
    const timer = setInterval(() => {
      const [lon, lat] = track[Math.min(i, track.length - 1)]
      i += 3
      simulatedBattery = Math.max(2, simulatedBattery - 1)
      onFix({ timestamp: Date.now(), coords: { latitude: lat, longitude: lon + (S.shift ? 0.0012 : 0), accuracy: 8 } })
    }, 5_500)
    return () => clearInterval(timer)
  },
}

async function keepAwake() {
  try { S.wakeLock = await navigator.wakeLock?.request('screen') } catch { /* sin Wake Lock: la pantalla puede apagarse */ }
}
function letSleep() {
  S.wakeLock?.release()
  S.wakeLock = null
}

async function setExpedition(patch) {
  S.expedition = { ...S.expedition, ...patch }
  await saveExpedition(S.expedition)
  // Copia el estado al servidor si se puede; si no, lo hará la sincronización.
  if (S.me) S.services?.createExpedition(S.expedition).catch(() => {})
  emit()
}

function track() {
  startTracking({ expeditionId: S.expedition.id, ...(S.simulate && { provider: simulator }) })
  keepAwake()
}

// Plan de salida: la vuelta prevista con el ritmo y la forma de llegar elegidos en «Cómo llegar y tu día»
// (#seguimiento/laguna69?ritmo=normal&opcion=0). Se sube al empezar, cuando todavía hay señal.
function departurePlan() {
  if (!S.route || S.route.mine) return { plan: null, expected_return_at: null }
  const at = getTrackingState().lastPosition
  return returnPlan({
    route: S.route, access: S.access?.rutas?.[S.route.areaId], optionIndex: Number(S.params.get('opcion') ?? 0),
    pace: S.params.get('ritmo') ?? 'normal', distanceToStartM: at ? metresBetween([at.longitude, at.latitude], S.route.track[0]) : 0
  })
}

async function begin(id, routeId) {
  chooseRoute(routeId)
  replay([])
  S.wayBack = null
  S.lastDeviation = 'none'
  S.sos = null
  S.batterySamples.length = 0
  S.notice = ''
  await setExpedition({ id, route_id: routeId || null, status: 'active', started_at: new Date().toISOString(), ended_at: null,
    ...departurePlan(), expected_contact_at: null, ...routeFields(S.matcher.get()), sharing: S.sharing })
  track()
  followGroup()
}

const actions = {
  start: routeId => begin(crypto.randomUUID(), routeId),
  async pause() {
    pauseTracking()
    letSleep()
    await setExpedition({ status: 'paused' })
  },
  async resume() {
    S.nav.startSegment()
    S.notice = ''
    // Tras recuperar la excursión o un error de permiso, el GPS está detenido y hay que volver a iniciarlo.
    if (getTrackingState().status === 'paused') {
      resumeTracking()
      keepAwake()
    } else track()
    await setExpedition({ status: 'active' })
  },
  async finish() {
    stopTracking()
    letSleep()
    await setExpedition({ status: 'finished', ended_at: new Date().toISOString() })
    followGroup()
  },
  async join(code) {
    const shared = await S.services.joinExpedition({ expeditionId: code, sharing: S.sharing })
    await begin(shared.id, shared.route_id)
  },
  setSharing(enabled) {
    S.sharing = enabled
    if (!S.expedition) return
    setExpedition({ sharing: enabled })  // sin compartir tampoco se informa por qué sendero va
    S.services.setSharing(S.expedition.id, enabled).catch(error => say(`No se pudo cambiar: ${error.message}`))
  },
  async sendSos(reason) {
    const position = getTrackingState().lastPosition ?? S.nav.positions().at(-1) ?? null
    S.sos = { status: 'pending' }
    emit()
    S.sos = await S.services.createIncident({ expeditionId: S.expedition.id, reason, position })
    toast(S.sos.status === 'sent' ? 'SOS enviado' : 'SOS guardado: se enviará cuando haya señal')
    emit()
  },
  async saveRoute(name) {
    await S.services.saveRoute(S.nav.toRoute(name))
    await loadMyRoutes()
  },
}

// Grupo -------------------------------------------------------------------------------------------------
async function followGroup() {
  S.stopGroup?.()
  S.stopGroup = null
  S.group.clear()
  emit()
  const { services, expedition } = S
  if (!services || !S.me || !expedition || expedition.status === 'finished') return
  const names = new Map()
  const loadNames = async () => {
    for (const m of await services.listMembers(expedition.id)) names.set(m.user_id, m.profile?.display_name ?? 'Integrante')
  }
  const show = position => {
    if (position.user_id === S.me?.id) return
    if (!names.has(position.user_id)) {
      names.set(position.user_id, 'Integrante')
      loadNames().then(() => show(position), () => {})
    }
    S.group.set(position.user_id, { name: names.get(position.user_id), position })
    emit()
  }
  try {
    await loadNames()
    S.stopGroup = services.subscribeGroupPositions(expedition.id, show)
    for (const position of await services.listGroupPositions(expedition.id)) show(position)
  } catch (error) {
    console.warn('Seguimiento del grupo:', error)
  }
}

// Agrega las rutas que el usuario grabó y guardó (necesita sesión y conexión).
async function loadMyRoutes() {
  S.routes = S.routes.filter(r => !r.mine)
  if (S.services && S.me) {
    try {
      S.routes.push(...(await S.services.listRoutes()).map(r => ({ ...r, mine: true })))
    } catch (error) {
      console.warn('Rutas grabadas:', error)
    }
  }
  if (S.route?.mine) S.route = routeById(S.route.id)
  // Excursión recuperada con una ruta grabada: la ruta llega después de la sesión, así que se recalcula la navegación.
  if (S.expedition?.route_id && !S.route) {
    chooseRoute(S.expedition.route_id)
    if (S.route) replay(S.nav.positions())
  }
  S.routesVersion++
  emit()
}

// SOS ------------------------------------------------------------------------------------------------------
async function refreshSos() {
  if (S.expedition) S.sos = (await listLocalIncidents()).filter(i => i.expedition_id === S.expedition.id).at(-1) ?? null
  emit()
}
function listenIncidents() {
  S.stopIncidents?.()
  S.stopIncidents = S.me && S.services.subscribeIncidents(async row => {
    const local = (await listLocalIncidents()).find(i => i.id === row.id)
    if (local) await saveIncident({ ...local, status: row.status })
    refreshSos()
  })
}
// ¿Llenó su ficha para el rescate? Se le recuerda en la pantalla (null: sin sesión o el servidor no la guarda).
async function checkInfo() {
  S.hasInfo = null
  if (!S.me || !S.services?.infoAvailable?.()) return
  const info = await S.services.getEmergencyInfo().catch(() => undefined)
  S.hasInfo = info === undefined || !S.services.infoAvailable() ? null : Boolean(info)
  emit()
}

// Cada posición del GPS ---------------------------------------------------------------------------------------
async function onPosition(position) {
  // Primero por dónde va: si tomó otro sendero, el desvío se mide contra ese y no contra el elegido.
  const match = S.matcher?.update(position)
  if (match?.changed) follow(match.routeId)
  const { deviation: raw, backToRoute } = S.nav.update(position)
  const deviation = onTheWay(position) ? 'none' : raw
  // Línea hacia el punto más cercano de la ruta mientras hay desvío, y vibración al empezar o empeorar.
  S.wayBack = deviation !== 'none' && backToRoute
    ? [[position.latitude, position.longitude], [backToRoute.point[1], backToRoute.point[0]]] : null
  if (deviation !== S.lastDeviation && deviation !== 'none') navigator.vibrate?.(deviation === 'alert' ? [400, 150, 400, 150, 400] : 300)
  S.lastDeviation = deviation
  if (match?.changed && S.expedition) await onRouteChange(match)
  emit()
  try {
    await savePosition(position)
    S.pending = (await pendingPositions(10_000)).length
  } catch (error) {
    S.notice = `No se pudo guardar la posición en el dispositivo: ${error.message}`
  }
  await warnBattery(position)
  emit()
}

// Aviso adelantado: si la batería se agotaría antes de la vuelta prevista, se le dice a AndesSAR mientras hay señal.
// El servidor marca la excursión como vencida si después de esa hora (+1 h) el teléfono no vuelve a dar señales.
async function warnBattery(position) {
  const { expedition } = S
  if (position.battery_percent == null || !expedition || expedition.status === 'finished') return
  S.batterySamples.push({ t: Date.parse(position.recorded_at), percent: position.battery_percent })
  if (S.batterySamples.length > 200) S.batterySamples.shift()
  const notice = batteryNotice(batteryForecast(S.batterySamples), expedition.expected_return_at, expedition.expected_contact_at)
  if (!notice) return
  await setExpedition({ expected_contact_at: notice, plan: { ...expedition.plan, aviso: {
    tipo: 'bateria', hora: notice, porcentaje: position.battery_percent, latitude: position.latitude, longitude: position.longitude } } })
  toast(`Batería baja: avisamos a AndesSAR que se agotaría hacia las ${hhmm(notice)}`)
}

// Arranque: una vez por app. Recupera la excursión que quedó abierta al cerrar la app (el GPS no siguió registrando).
let ready = null
function init({ simulate = false, simulateRoute = null } = {}) {
  ready ??= (async () => {
    S.simulate = simulate
    S.simulateRoute = simulateRoute
    const get = file => fetch(asset(file)).then(response => response.ok ? response.json() : null, () => null)
    const [routes, access] = await Promise.all([get('rutas.json'), get('acceso.json')])
    S.routes = routes ?? []
    S.access = access
    S.routesVersion++
    subscribePosition(onPosition)
    subscribeState(emit)
    watchConnectivity(value => { S.online = value; emit() })
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible' && getTrackingState().status === 'tracking') keepAwake()
    })
    // Servicios en línea: opcionales, para que el seguimiento funcione sin config.mjs o sin servidor.
    try {
      S.services = Object.assign({}, ...Object.values(await loadServices()))
    } catch (error) {
      console.warn('Funciones en línea desactivadas:', error)
    }
    const saved = await getActiveExpedition()
    if (saved) {
      chooseRoute(saved.route_id)
      const positions = await listPositions(saved.id)
      replay(positions)
      S.pending = (await pendingPositions(10_000)).length
      S.sharing = saved.sharing !== false
      await setExpedition({ ...saved, status: 'paused', ...routeFields(S.matcher.get()) })
      await refreshSos()
      S.notice = `Excursión recuperada con ${positions.length} posiciones. Pulsa Reanudar para seguir.`
    }
    if (S.services) {
      // La sesión es la de toda la app (#cuenta): se sigue a quien la tenga abierta, también si cambia.
      const signedIn = user => {
        if ((user?.id ?? null) === (S.me?.id ?? null) && S.me !== undefined) return
        S.me = user
        loadMyRoutes()
        followGroup()
        listenIncidents()
        checkInfo()
      }
      S.me = undefined
      signedIn(await S.services.currentUser().catch(() => null))
      S.services.onAuthChange(signedIn)
      S.services.startSync({
        onResult: async result => {
          S.lastSync = { ...result, at: new Date() }
          S.pending = (await pendingPositions(10_000)).length
          refreshSos()
        },
      })
    }
    emit()
  })()
  return ready
}

// Pantalla -------------------------------------------------------------------------------------------------
const MARKUP = `
  <p id="aviso" class="seg-aviso" role="status"></p>
  <section id="estado" class="seg-estado" data-nivel="neutro" aria-live="polite">
    <p class="seg-etiqueta"><span class="faro" aria-hidden="true"></span><span id="estado-etiqueta"></span></p>
    <p class="seg-dato" id="estado-dato"></p>
    <p class="seg-detalle" id="estado-detalle"></p>
  </section>
  <ul class="seg-chips" id="chips" aria-label="Estado del teléfono"></ul>
  <p id="plan-vuelta" class="seg-plan" role="status" hidden></p>
  <div id="mapa" role="region" aria-label="Mapa del seguimiento"></div>
  <section class="seg-tarjeta">
    <label class="seg-campo" id="campo-ruta">Ruta <select id="ruta"></select></label>
    <label id="simulacion" hidden><input type="checkbox" id="desvio"> Simular desvío de ~130 m</label>
    <div class="seg-botones">
      <button id="iniciar" class="principal">Iniciar</button>
      <button id="pausar">Pausar</button>
      <button id="reanudar" class="principal">Reanudar</button>
      <button id="finalizar">Finalizar</button>
    </div>
    <div class="seg-botones" id="exportar">
      <button id="gpx">Descargar GPX</button>
      <button id="geojson">GeoJSON</button>
      <button id="guardar-ruta" hidden>Guardar como ruta</button>
    </div>
  </section>
  <section id="sos-panel" class="seg-tarjeta seg-sos-estado" hidden>
    <p class="eyebrow">Tu SOS</p>
    <p id="sos-estado" role="status"></p>
    <ol class="pasos" id="sos-pasos"><li>Enviado</li><li>Atendido</li><li>Cerrado</li></ol>
  </section>
  <p id="ficha-aviso" class="seg-plan" hidden>Completa tu <a href="#cuenta">ficha para el rescate</a>: teléfono, contacto de emergencia y salud. Solo la ven los rescatistas si pides ayuda o no vuelves a tiempo.</p>
  <section id="grupo" class="seg-tarjeta" hidden>
    <p class="eyebrow">Grupo</p>
    <div id="grupo-codigo" class="seg-codigo">
      <code id="exp-id">—</code>
      <button id="copiar">Copiar código</button>
    </div>
    <button id="abrir-unirse">Unirme a un grupo</button>
    <label class="seg-check"><input type="checkbox" id="compartir" checked> Compartir mi ubicación</label>
  </section>
  <section id="cuenta-tarjeta" class="seg-tarjeta seg-cuenta" aria-label="Cuenta" hidden>
    <p class="eyebrow" id="cuenta-titulo">Inicia sesión para el SOS y el grupo</p>
    <div id="cuenta"></div>
  </section>
  <details class="seg-tarjeta seg-detalles">
    <summary>Datos del GPS</summary>
    <dl id="datos"></dl>
  </details>
  <button id="abrir-sos" class="seg-sos" hidden>SOS</button>
  <dialog id="hoja-sos" class="hoja" aria-labelledby="hoja-sos-titulo">
    <form method="dialog">
      <span class="agarre" aria-hidden="true"></span>
      <h2 id="hoja-sos-titulo">¿Enviar SOS?</h2>
      <p class="seg-muted">Los rescatistas recibirán tu ubicación, tu ruta y tu ficha para el rescate.</p>
      <fieldset class="opciones">
        <legend>Motivo</legend>
        <label class="opcion"><input type="radio" name="motivo" value="Lesión" checked> Lesión</label>
        <label class="opcion"><input type="radio" name="motivo" value="Me perdí"> Me perdí</label>
        <label class="opcion"><input type="radio" name="motivo" value="Mal tiempo"> Mal tiempo</label>
        <label class="opcion"><input type="radio" name="motivo" value="Otro"> Otro</label>
      </fieldset>
      <button id="sos" class="seg-enviar-sos">Enviar SOS</button>
      <button value="cancelar" formnovalidate>Cancelar</button>
    </form>
  </dialog>
  <dialog id="hoja-unirse" class="hoja" aria-labelledby="hoja-unirse-titulo">
    <form method="dialog">
      <span class="agarre" aria-hidden="true"></span>
      <h2 id="hoja-unirse-titulo">Unirme a un grupo</h2>
      <label class="seg-campo">Código del grupo <input id="unirse-id" autocomplete="off" spellcheck="false"></label>
      <button id="unirse" class="principal">Unirme</button>
      <button value="cancelar" formnovalidate>Cancelar</button>
    </form>
  </dialog>
  <p id="toast" class="toast" role="status"></p>`

// root: contenedor. routeId: ruta elegida al llegar (#seguimiento/laguna69). params: ritmo, opcion y simular.
// fullAccount: formulario de cuenta en la propia pantalla (prueba.html); en la app la cuenta es #cuenta.
// openSos: abre la hoja del SOS al llegar (#seguimiento/sos, desde el botón SOS de las otras pestañas).
export function mountTracking(root, { routeId = null, params = new URLSearchParams(), fullAccount = false, openSos = false } = {}) {
  const L = globalThis.L
  root.classList.add('seguimiento', 'seg-vista')
  root.innerHTML = MARKUP
  const $ = id => root.querySelector(`#${id}`)
  let disposed = false, exporting = false, toastTimer = null, shownRoute, shownArea, overlay = null, routesShown = -1

  const map = coverMap(L.map($('mapa'), { zoomSnap: .5 }), REGION).setView([-9.3, -77.5], 9)
  const tiles = asset('teselas/satelite/{z}/{x}/{y}.webp').replaceAll('%7B', '{').replaceAll('%7D', '}')
  L.tileLayer(tiles, { bounds: REGION, minZoom: 7, maxNativeZoom: 13, maxZoom: 16, noWrap: true }).addTo(map)
  map.attributionControl.setPrefix(false).addAttribution('Copernicus Sentinel-2 · © OpenStreetMap')
  const planned = L.polyline([], { color: '#965018', weight: 4, dashArray: '7 5' }).addTo(map)
  const actual = L.polyline([], { color: '#0f7b5f', weight: 5, opacity: .9 }).addTo(map)
  const walked = L.polyline([], { color: '#1f5fbf', weight: 4 }).addTo(map)
  const here = L.circle([0, 0], { radius: 0, color: '#1f5fbf' })
  const wayBack = L.polyline([], { color: '#e5484d', weight: 3, dashArray: '2 6' }).addTo(map)
  const groupLayer = L.layerGroup().addTo(map)
  let choices = null

  // Sin ruta elegida: los destinos como puntos para tocar. Etiquetas alternadas para que los cercanos no se tapen.
  function showChoices(visible) {
    if (visible && !choices && S.routes.length) {  // las rutas llegan después del primer dibujo
      choices = L.featureGroup(S.routes.filter(r => r.id === r.areaId).sort((a, b) => b.track[0][1] - a.track[0][1]).map((r, i) =>
        L.circleMarker(latLngs(r.track)[0], { radius: 7, color: '#fff', weight: 2, fillColor: '#175343', fillOpacity: 1 })
          .bindTooltip(r.name, { permanent: true, interactive: true, direction: i % 2 ? 'left' : 'right' })
          .on('click', () => trackingActive() || chooseRoute(r.id))))
    }
    if (!choices) return
    if (visible && !map.hasLayer(choices)) map.fitBounds(choices.addTo(map).getBounds(), { padding: [30, 30], animate: false })
    else if (!visible) choices.remove()
  }

  function drawMap() {
    const route = S.route
    if (route?.id !== shownRoute) {
      shownRoute = route?.id
      planned.setLatLngs(route ? latLngs(route.track) : [])
      if (route?.areaId !== shownArea) {
        overlay?.remove()
        overlay = route?.areaId ? L.imageOverlay(asset(`mapas/${route.areaId}.webp`), route.bounds).addTo(map).bringToBack() : null
        shownArea = route?.areaId
      }
      // Sin animación: un encuadre animado seguido de otro pierde el segundo al terminar (Leaflet).
      if (route) map.fitBounds(route.bounds ?? planned.getBounds(), { animate: false })
    }
    showChoices(!route && !trackingActive())
    actual.setLatLngs(S.following && S.following !== route?.id ? latLngs(routeById(S.following)?.track ?? []) : [])
    walked.setLatLngs(S.nav.tracks().map(latLngs))
    wayBack.setLatLngs(S.wayBack ?? [])
    const p = getTrackingState().lastPosition ?? S.nav.positions().at(-1)
    if (p) here.setLatLng([p.latitude, p.longitude]).setRadius(p.accuracy_m ?? 0).addTo(map)
    groupLayer.clearLayers()
    for (const { name, position } of S.group.values()) {
      L.circleMarker([position.latitude, position.longitude], { radius: 8, color: '#7a1fa2' })
        // El nombre lo escribe cada integrante: como texto, no como HTML (bindTooltip interpreta HTML).
        .bindTooltip(Object.assign(document.createElement('span'), { textContent: `${name} · ${new Date(position.recorded_at).toLocaleTimeString()}` }))
        .addTo(groupLayer)
    }
  }

  function fillRoutes() {
    const select = $('ruta')
    if (routesShown !== S.routesVersion || !select.options.length) {
      routesShown = S.routesVersion
      select.replaceChildren(new Option('Sin ruta', ''), ...S.routes.filter(r => !r.mine).map(r => new Option(routeName(r), r.id)))
      const mine = S.routes.filter(r => r.mine)
      if (mine.length) {
        const group = Object.assign(document.createElement('optgroup'), { label: 'Mis rutas grabadas' })
        group.append(...mine.map(r => new Option(r.name, r.id)))
        select.append(group)
      }
    }
    select.value = S.route?.id ?? ''
  }

  function syncText() {
    if (!S.services) return 'sin servidor configurado'
    if (!S.me) return 'inicia sesión para enviar'
    if (!S.lastSync) return '—'
    if (S.lastSync.error) return `falló: ${S.lastSync.error.message ?? S.lastSync.error}`
    return `enviadas ${S.lastSync.sent} a las ${S.lastSync.at.toLocaleTimeString()}`
  }

  // Tarjeta de estado: nivel de riesgo (bajo/medio/alto), un dato grande y una línea de detalle.
  function statusCard(gps, status, open, p) {
    const { route, expedition, following } = S
    const walkedText = `${km1(status.distanceM)} km · ${clock(status.elapsedS)}`
    const back = status.backToRoute && `${Math.round(status.backToRoute.distanceM)} m hacia el ${compass(status.backToRoute.bearingDeg)}`
    if (!open) {
      return expedition?.status === 'finished'
        ? ['neutro', 'Excursión finalizada', `${km1(status.distanceM)} km`, clock(status.elapsedS)]
        : ['neutro', 'Listo para salir', route?.name ?? 'Elige una ruta', '']
    }
    if (gps.error) return ['medio', 'Sin GPS', label(gps.error), walkedText]
    if (expedition.status === 'paused') return ['neutro', 'En pausa', route && status.remainingM !== null ? `Faltan ${km1(status.remainingM)} km` : `${km1(status.distanceM)} km`, walkedText]
    if (!following) return ['neutro', 'Registrando', `${km1(status.distanceM)} km`, clock(status.elapsedS)]
    if (onTheWay(p)) {
      return ['neutro', 'Camino al inicio', `${km1(metresBetween([p.longitude, p.latitude], route.track[0]))} km al inicio`,
        `${route.name} · el aviso de desvío empieza en el sendero`]
    }
    if (status.deviation === 'alert') return ['alto', 'Fuera del sendero', back ?? '—', `Desde las ${new Date(status.deviatedSince).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`]
    if (status.deviation === 'warning') return ['medio', 'Posible desvío', back ?? '—', 'Vuelve al sendero']
    if (status.remainingM === null) return ['bajo', 'Buscando tu posición', '…', '']
    if (following !== route?.id) return ['bajo', routeName(routeById(following)), `Faltan ${km1(status.remainingM)} km`,
      route ? 'No es la ruta que elegiste: te guiamos por esta' : walkedText]
    return ['bajo', 'En el sendero', `Faltan ${km1(status.remainingM)} km`, walkedText]
  }

  function chip(icon, text, tone = '') {
    const li = Object.assign(document.createElement('li'), { className: `seg-chip ${tone}` })
    li.innerHTML = `<svg class="icon" aria-hidden="true"><use href="#i-${icon}"/></svg>`
    li.append(text)
    return li
  }

  function render() {
    if (disposed) return
    const { expedition, route, nav, sos, services, me } = S
    const gps = getTrackingState()
    const status = nav.getStatus()
    const p = gps.lastPosition ?? nav.positions().at(-1)
    const open = trackingActive()
    fillRoutes()
    drawMap()
    $('aviso').textContent = S.notice

    const [level, title, datum, detail] = statusCard(gps, status, open, p)
    const back = open && expedition.expected_return_at
    $('plan-vuelta').hidden = !back
    if (back) {
      const alarm = Date.parse(expedition.expected_return_at) + RETURN_GRACE_MIN * 60_000
      $('plan-vuelta').textContent = `Vuelta prevista ${hhmm(expedition.expected_return_at)}. Si a las ${hhmm(alarm)} no finalizas, ` +
        `AndesSAR verá la excursión como vencida${me ? '' : ' (inicia sesión para que le llegue)'}.` +
        (expedition.expected_contact_at ? ` Aviso de batería enviado: se agotaría hacia las ${hhmm(expedition.expected_contact_at)}.` : '')
    }
    $('estado').dataset.nivel = level
    $('estado').classList.toggle('vivo', gps.status === 'tracking')
    $('estado-etiqueta').textContent = title
    $('estado-dato').textContent = datum
    $('estado-detalle').textContent = detail

    const chips = []
    if (open && gps.signal) chips.push(chip('gps', gps.power === 'idle' ? 'Ahorro de batería' : SIGNAL[gps.signal], gps.signal === 'ok' ? '' : 'medio'))
    if (!S.online) chips.push(chip('nube', 'Sin red', 'medio'))
    else if (open && me && S.pending) chips.push(chip('nube', `${S.pending} por enviar`))
    if (open && p?.battery_percent != null) chips.push(chip('bateria', `${p.battery_percent} %`, p.battery_percent <= 20 ? 'alto' : ''))
    if (S.group.size) chips.push(chip('grupo', `${S.group.size} en el grupo`))
    $('chips').replaceChildren(...chips)

    // Filas de "Datos del GPS" (las pruebas e2e las leen por su título).
    const match = S.matcher?.get()
    const rows = [
      ['Excursión', expedition ? label(expedition.status) : 'sin iniciar'],
      ['GPS', `${label(gps.status)}${gps.signal ? ` · señal ${label(gps.signal)}` : ''}` +
        (gps.power === 'idle' ? ' · ahorro de batería: sin movimiento, comprueba cada minuto' : '')],
      ['Recorrido', `${km(status.distanceM)} km en ${clock(status.elapsedS)}`],
      ['Ruta elegida', routeName(route)],
      ['Por dónde vas', match && expedition ? `${ROUTE_STATUS[match.status]}${match.routeId && match.status !== 'approach'
        ? ` · ${routeName(routeById(match.routeId))}` : ''}` : '—'],
      ['Estado en la ruta', S.following && !onTheWay(p) ? label(status.deviation) : '—'],
      ['Progreso en la ruta', status.alongM === null ? '—'
        : `${km(status.alongM)} de ${km(status.routeLengthM)} km (faltan ${km(status.remainingM)})`],
      ['Para volver a la ruta', status.deviation !== 'none' && status.backToRoute
        ? `${Math.round(status.backToRoute.distanceM)} m hacia el ${compass(status.backToRoute.bearingDeg)}` : '—'],
      ['Fuera del sendero desde', status.deviatedSince ? new Date(status.deviatedSince).toLocaleTimeString() : '—'],
      ['Posición', p ? `${p.latitude.toFixed(6)}, ${p.longitude.toFixed(6)} ± ${Math.round(p.accuracy_m)} m` : '—'],
      ['Altitud', fixed(p?.altitude_m, 0, 'm')],
      ['Vuelta prevista', expedition?.expected_return_at ? hhmm(expedition.expected_return_at) : '—'],
      ['Pendientes de enviar', `${S.pending} posiciones`],
      ['Último envío', syncText()],
      ['Grupo', services ? `${S.group.size} integrantes visibles en el mapa` : '—'],
    ]
    $('datos').replaceChildren(...rows.flatMap(([term, value]) => [
      Object.assign(document.createElement('dt'), { textContent: term }),
      Object.assign(document.createElement('dd'), { textContent: value }),
    ]))

    // Solo se muestran los botones que sirven en este momento.
    const tracks = nav.tracks().length > 0
    $('campo-ruta').hidden = $('iniciar').hidden = open
    $('pausar').hidden = gps.status !== 'tracking'
    $('reanudar').hidden = !open || gps.status === 'tracking'
    $('finalizar').hidden = !open
    $('exportar').hidden = open || !tracks
    $('gpx').disabled = $('geojson').disabled = exporting
    $('guardar-ruta').hidden = !services || !me
    $('exp-id').textContent = expedition?.id ?? '—'
    $('grupo').hidden = !services || !me
    $('grupo-codigo').hidden = !open
    $('abrir-unirse').hidden = open
    $('compartir').checked = S.sharing
    $('abrir-sos').hidden = !services || !open
    $('ficha-aviso').hidden = S.hasInfo !== false
    $('sos-panel').hidden = !sos
    $('sos-estado').textContent = sos ? SOS_LABELS[sos.status] : ''
    const step = SOS_STEPS.indexOf(sos?.status)
    $('sos-pasos').querySelectorAll('li').forEach((li, i) => li.classList.toggle('hecho', i <= step))
  }

  const showToast = text => {
    $('toast').textContent = text
    clearTimeout(toastTimer)
    toastTimer = setTimeout(() => { $('toast').textContent = '' }, 4_000)
  }
  const fail = prefix => error => say(`${prefix}: ${error.message}`)

  // Hojas inferiores: se cierran al tocar fuera (el formulario ocupa toda la hoja). Sin return: false cancelaría el clic.
  for (const sheet of root.querySelectorAll('dialog.hoja')) sheet.onclick = event => { if (event.target === sheet) sheet.close() }
  $('ruta').onchange = () => chooseRoute($('ruta').value)
  $('desvio').onchange = () => { S.shift = $('desvio').checked }
  $('iniciar').onclick = () => actions.start($('ruta').value)
  $('pausar').onclick = () => actions.pause()
  $('reanudar').onclick = () => actions.resume()
  $('finalizar').onclick = () => actions.finish()
  const stamp = () => new Date().toISOString().slice(0, 16).replace(':', '')
  async function exportTrack(extension, mime, contents) {
    if (exporting) return
    exporting = true
    render()
    try {
      const result = await exportAppFile(`recorrido-${stamp()}.${extension}`, mime, contents)
      if (exportMessages[result]) showToast(exportMessages[result])
    } catch (error) {
      say(`No se pudo exportar el recorrido. ${error.message}`)
    } finally {
      exporting = false
      render()
    }
  }
  $('gpx').onclick = () => exportTrack('gpx', 'application/gpx+xml', exportGpx(`Recorrido ${S.route?.name ?? ''}`.trim(), S.nav.tracks()))
  $('geojson').onclick = () => exportTrack('geojson', 'application/geo+json', JSON.stringify(S.nav.toGeoJSON(S.route?.name)))
  $('guardar-ruta').onclick = async () => {
    const name = prompt('Nombre de la ruta', `Recorrido del ${new Date().toLocaleDateString()}`)?.trim()
    if (!name) return
    try {
      await actions.saveRoute(name)
      showToast(`Ruta «${name}» guardada`)
    } catch (error) {
      say(`No se pudo guardar la ruta (necesita conexión y sesión): ${error.message}`)
    }
  }
  $('copiar').onclick = () => navigator.clipboard.writeText(S.expedition.id).then(() => showToast('Código copiado'), () => {})
  $('abrir-unirse').onclick = () => $('hoja-unirse').showModal()
  $('unirse').onclick = () => actions.join($('unirse-id').value.trim())
    .then(() => showToast('Te uniste al grupo'), fail('No se pudo unir al grupo'))
  $('compartir').onchange = () => actions.setSharing($('compartir').checked)
  $('abrir-sos').onclick = () => $('hoja-sos').showModal()
  $('sos').onclick = () => actions.sendSos(root.querySelector('#hoja-sos form').elements.motivo.value).catch(fail('No se pudo enviar el SOS'))

  listeners.add(render)
  toasts.add(showToast)
  const ticker = setInterval(render, 1_000)
  if (!isSecureContext) S.notice ||= 'El GPS solo funciona con HTTPS o en localhost.'

  init({ simulate: params.has('simular'), simulateRoute: params.get('simular') }).then(() => {
    if (disposed) return
    $('simulacion').hidden = !S.simulate
    if (!trackingActive()) {
      S.params = params
      if (routeId !== null || !S.expedition) chooseRoute(routeId ?? S.route?.id ?? '')
    }
    if (S.services) {
      $('cuenta-tarjeta').hidden = false
      mountAccount($('cuenta'), S.services, user => { $('cuenta-titulo').hidden = Boolean(user) }, { compact: !fullAccount })
    }
    render()
    map.invalidateSize()
    if (openSos && S.services && trackingActive()) $('hoja-sos').showModal()
  })
  render()

  return () => {
    disposed = true
    listeners.delete(render)
    toasts.delete(showToast)
    clearInterval(ticker)
    clearTimeout(toastTimer)
    map.remove()
  }
}
