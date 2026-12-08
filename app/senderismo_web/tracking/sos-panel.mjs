// Panel de SOS para rescatistas: cuenta, incidentes en tiempo real, contexto de la ruta en Senda, pronóstico del
// modelo en el lugar, excursiones vencidas y misiones ligadas al SOS. Lo usan tracking/sar-prueba.html y AndesSAR
// (#sar-sos). Devuelve una función que lo desmonta.
import { mountAccount } from './tracking-ui.mjs'
import { forecastAt } from '../services/weather.mjs'
import { loadServices } from '../services/cargar.mjs'
import { overdue } from './vuelta.mjs'
import { contextLines, missionFromAlert, nearestAccess, searchArea, trailContext, worstStretch } from '../sar/sos-context.mjs'
import { createMissionStore } from '../sar/mission-store.mjs'
import { rememberMission } from '../sar/navigation.mjs'

const STATUS = { sent: 'Nuevo: sin atender', acknowledged: 'Atendido', closed: 'Cerrado' }
const OVERDUE_POLL_MS = 60_000

const el = (tag, text, props = {}) => Object.assign(document.createElement(tag), { textContent: text ?? '', ...props })
const hour = iso => new Date(iso).toLocaleTimeString('es-PE', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'America/Lima' })
const n0 = v => Math.round(v)
const asset = path => new URL(`../${path}`, import.meta.url).href

// Rutas, acceso y caminos de Senda: se piden una vez.
let senda = null
function loadSenda() {
  const get = file => fetch(asset(file)).then(response => response.ok ? response.json() : null, () => null)
  senda ??= Promise.all(['rutas.json', 'acceso.json', 'caminos.json'].map(get)).then(([routes, access, roads]) => ({
    routes: new Map((routes ?? []).map(route => [route.id, route])), access: access?.rutas ?? {}, roads: roads?.rutas ?? {}
  }))
  return senda
}
// Pronóstico del modelo a lo largo de una ruta (/api/pronostico), para el tramo más expuesto.
const routeForecasts = new Map()
function routeForecast(id) {
  if (!routeForecasts.has(id)) {
    routeForecasts.set(id, fetch(asset(`api/pronostico/${encodeURIComponent(id)}?modo=vivo`))
      .then(response => response.ok ? response.json() : null, () => null))
  }
  return routeForecasts.get(id)
}

// options.baseLayer(L) → capa base del mapa; options.bounds → encuadre inicial (si no, la Cordillera Blanca).
// options.services → servicios ya cargados (pruebas); si no, se cargan los de Supabase.
export function mountSosPanel(root, { L = globalThis.L, baseLayer, bounds, services: injected } = {}) {
  root.classList.add('sos-panel')
  root.innerHTML = `
    <section id="sos-cuenta" class="sos-cuenta" aria-label="Cuenta"></section>
    <p id="sos-aviso" class="sos-aviso" role="status"></p>
    <div id="sos-mapa" class="sos-mapa"></div>
    <h2 class="sos-titulo" id="sos-vencidas-titulo" hidden>Excursiones vencidas</h2>
    <p class="sos-nota" id="sos-vencidas-nota" hidden>No volvieron a la hora prevista (+1 h) o dejaron de dar señales después de avisar. No pidieron ayuda.</p>
    <ul id="sos-vencidas" class="sos-incidentes" aria-live="polite"></ul>
    <h2 class="sos-titulo">Incidentes <span id="sos-abiertos"></span></h2>
    <ul id="sos-incidentes" class="sos-incidentes" aria-live="polite"></ul>`
  const $ = id => root.querySelector(`#${id}`)
  const say = text => { $('sos-aviso').textContent = text }

  const map = L.map($('sos-mapa'))
  if (bounds) map.fitBounds(bounds)
  else map.setView([-9.3, -77.5], 9)
  baseLayer?.(L).addTo(map)
  const incidentLayer = L.layerGroup().addTo(map)
  const groupLayer = L.layerGroup().addTo(map)

  let services = null, incidents = [], late = [], stopIncidents = null, stopGroup = null, pollTimer = null, disposed = false
  const forecasts = new Map() // id del incidente → pronóstico, error o carga en curso; se pide una vez
  const contexts = new Map()  // clave (incidente o exp:<id>) → contexto de Senda, error o carga en curso
  let missions = null
  try { missions = createMissionStore() } catch { /* sin almacenamiento local: no se crean misiones */ }

  async function refresh() {
    try {
      incidents = await services.incidents.listIncidents()
      if (!disposed) render()
    } catch (error) {
      say(`No se pudieron cargar los incidentes: ${error.message}`)
    }
  }

  // Excursiones vencidas sin SOS abierto (RLS solo deja ver al rescatista las que necesitan rescate).
  async function pollOverdue() {
    try {
      const open = new Set(incidents.filter(i => i.status !== 'closed').map(i => i.expedition_id))
      const rows = (await services.expeditions.listRescueExpeditions()).filter(e => overdue(e) && !open.has(e.id))
      for (const expedition of rows) {
        const positions = await services.expeditions.listGroupPositions(expedition.id).catch(() => [])
        expedition.lastPosition = positions.sort((a, b) => b.recorded_at.localeCompare(a.recorded_at))[0] ?? expedition.plan?.aviso ?? null
        contexts.delete(`exp:${expedition.id}`)
      }
      late = rows
      if (!disposed) render()
    } catch (error) {
      console.warn('Excursiones vencidas:', error.message)
    }
  }

  async function act(action, id) {
    try {
      await action(id)
      await refresh()
    } catch (error) {
      say(error.message)
    }
  }

  // Última posición de cada integrante que comparte, en tiempo real, mientras necesite rescate.
  async function followExpedition({ expedition_id, latitude, longitude }) {
    const { subscribeGroupPositions, listGroupPositions } = services.expeditions
    stopGroup?.()
    groupLayer.clearLayers()
    const markers = new Map()
    const show = p => {
      const marker = markers.get(p.user_id) ?? L.circleMarker([0, 0], { radius: 7, color: '#7a1fa2' }).addTo(groupLayer)
      marker.setLatLng([p.latitude, p.longitude]).bindTooltip(`Integrante · ${new Date(p.recorded_at).toLocaleTimeString()}`)
      markers.set(p.user_id, marker)
    }
    stopGroup = subscribeGroupPositions(expedition_id, show)
    for (const p of await listGroupPositions(expedition_id)) show(p)
    if (latitude != null) map.setView([latitude, longitude], 15)
  }

  // Contexto de Senda: ruta, avance, plan, acceso en vehículo y tramo más expuesto según el modelo.
  async function buildContext(expeditionId, position, known) {
    const [{ routes, access, roads }, expedition] = await Promise.all([loadSenda(),
      known ?? services.expeditions.getExpeditionRow(expeditionId).catch(() => null)])
    const route = routes.get(expedition?.route_id) ?? null
    const point = position?.latitude != null ? [position.longitude, position.latitude] : null
    const trail = route && point ? trailContext(point, route) : null
    const near = route && point ? nearestAccess(point, route, access[route.areaId], roads[route.areaId]) : null
    const worst = route ? worstStretch(await routeForecast(route.id)) : null
    return { expedition, route, point, lines: contextLines({ route, trail, access: near, expedition, worst, late: overdue(expedition) }) }
  }
  function contextFor(key, expeditionId, position, known) {
    if (!contexts.has(key)) {
      contexts.set(key, { loading: true })
      buildContext(expeditionId, position, known)
        .then(value => contexts.set(key, value), error => contexts.set(key, { error: error.message }))
        .then(() => disposed || render())
    }
    return contexts.get(key)
  }
  function contextBox(context) {
    const box = el('section', '', { className: 'sos-contexto', ariaLabel: 'Contexto de la ruta en Senda' })
    if (context.loading) box.append(el('p', 'Contexto de Senda: cargando…'))
    else if (context.error) box.append(el('p', `Contexto de Senda no disponible: ${context.error}`))
    else if (!context.lines.length) box.append(el('p', 'Sin ruta de Senda asociada.'))
    else box.append(el('p', 'Contexto de Senda', { className: 'sos-contexto-titulo' }), ...context.lines.map(line => el('p', line)))
    return box
  }

  // Misión ligada a un SOS (o a una excursión vencida): una por alerta, compartida si hay sesión y migración.
  const existingMission = (incident, expedition) => missions?.list().find(m => incident
    ? m.incident_id === incident.id : m.expedition_id === expedition?.id && !m.incident_id)
  function openMission(id) {
    rememberMission(id)
    if (document.querySelector('.ag-sar-nav')) location.hash = `sar-mapa/${id}`
    else location.href = asset(`index.html#sar-mapa/${id}`)
  }
  async function createMission(context, incident = null) {
    let mission = existingMission(incident, context.expedition)
    try {
      if (!mission && incident) {
        const shared = await services.missions.missionForIncident(incident.id).catch(() => null)
        if (shared) mission = missions.merge([shared]).find(m => m.id === shared.id)
      }
      if (!mission) {
        mission = missions.save(missionFromAlert({ incident, expedition: context.expedition, route: context.route,
          position: context.point, lines: context.lines }))
        const vertices = context.route && context.point ? searchArea(context.point, context.route) : null
        if (vertices) mission = missions.saveSearchPlan(mission.id, { latitude: mission.latitude, longitude: mission.longitude, vertices, grid: 3 })
        try {
          await services.missions.pushMission(mission)
        } catch (error) {
          // Otro rescatista la creó al mismo tiempo (una misión por SOS): se usa la suya.
          const shared = incident && await services.missions.missionForIncident(incident.id).catch(() => null)
          if (shared && shared.id !== mission.id) {
            missions.remove(mission.id)
            mission = missions.merge([shared]).find(m => m.id === shared.id)
          } else console.warn('Misión solo en este dispositivo:', error.message)
        }
      }
      openMission(mission.id)
    } catch (error) {
      say(`No se pudo crear la misión: ${error.message}`)
    }
  }
  function missionButton(context, incident = null) {
    if (!missions || context.loading || context.error) return null
    const found = existingMission(incident, context.expedition)
    return el('button', found ? 'Abrir misión' : 'Crear misión', { type: 'button', className: 'principal',
      onclick: () => found ? openMission(found.id) : createMission(context, incident) })
  }

  // Pronóstico del modelo en el lugar del SOS (próximas 12 h), solo para incidentes abiertos con ubicación.
  function forecastBox(incident) {
    if (incident.status === 'closed' || incident.latitude === null) return null
    if (!forecasts.has(incident.id)) {
      forecasts.set(incident.id, { loading: true })
      forecastAt(incident)
        .then(f => forecasts.set(incident.id, { f }), error => forecasts.set(incident.id, { error: error.message }))
        .then(() => disposed || render())
    }
    const { loading, error, f } = forecasts.get(incident.id)
    const box = el('section', '', { className: 'meteo', ariaLabel: 'Pronóstico en el lugar del SOS' })
    const only = text => { box.append(el('p', `Pronóstico en el lugar: ${text}`)); return box }
    if (loading) return only('cargando…')
    if (error) return only(`no disponible. ${error}`)
    if (!f.source) return only(`sin datos. ${f.warnings.join(' ')}`)
    const label = f.source === 'ia' ? `modelo de 3 km${f.cellElevationM === null ? '' : `, celda a ${n0(f.cellElevationM)} m`}` : 'GFS de ~27 km, fuera de la zona del modelo'
    if (f.source === 'ia') box.append(el('span', 'Modelo BurrosMX · 3 km', { className: 'model-seal' }))
    box.append(
      el('p', `Pronóstico en el lugar (próximas ${f.hours} h · ${label})`, { style: 'font-weight:700' }),
      el('p', `Ahora: ${n0(f.now.temperatureC)} °C · viento ${n0(f.now.windKmh)} km/h · humedad ${n0(f.now.humidityPct)} %`),
      el('p', `Mínima: ${n0(f.coldest.temperatureC)} °C a las ${hour(f.coldest.time)} · viento máximo: ${n0(f.windiest.windKmh)} km/h a las ${hour(f.windiest.time)}`),
    )
    if (f.notice) box.append(el('p', f.notice))
    return box
  }

  function lateItem(expedition) {
    const p = expedition.lastPosition
    const due = overdue(expedition)
    if (p?.latitude != null) {
      L.circleMarker([p.latitude, p.longitude], { radius: 9, color: '#b26b00' })
        .bindTooltip(el('span', `Vencida · ${expedition.owner?.display_name ?? 'Senderista'}`)).addTo(incidentLayer)
    }
    const context = contextFor(`exp:${expedition.id}`, expedition.id, p, expedition)
    const actions = el('div', '', { className: 'sos-acciones' })
    actions.append(...[missionButton(context),
      el('button', 'Seguir al grupo', { type: 'button', onclick: () => followExpedition({ expedition_id: expedition.id, ...p }).catch(e => say(e.message)) })
    ].filter(Boolean))
    const item = el('li', '', { className: 'sos-incidente vencida' })
    item.append(
      el('p', `Vencida · ${due?.reason === 'contacto' ? 'sin señales tras el aviso de batería' : 'no volvió a tiempo'}`, { className: 'sos-estado' }),
      el('p', `${expedition.owner?.display_name ?? 'Senderista'} · última posición ${p?.recorded_at ? `a las ${hour(p.recorded_at)}` : p ? 'la del aviso de batería' : 'desconocida'}`),
      contextBox(context), actions)
    return item
  }

  function render() {
    const { acknowledgeIncident, closeIncident } = services?.incidents ?? {}
    incidentLayer.clearLayers()
    $('sos-vencidas-titulo').hidden = $('sos-vencidas-nota').hidden = !late.length
    $('sos-vencidas').replaceChildren(...late.map(lateItem))
    $('sos-abiertos').textContent = `(${incidents.filter(i => i.status !== 'closed').length} abiertos)`
    $('sos-incidentes').replaceChildren(...incidents.map(i => {
      const when = new Date(i.recorded_at).toLocaleString()
      const where = i.latitude === null ? 'sin ubicación' : `${i.latitude.toFixed(5)}, ${i.longitude.toFixed(5)} ± ${Math.round(i.accuracy_m ?? 0)} m`
      if (i.latitude !== null) {
        L.circleMarker([i.latitude, i.longitude], { radius: 9, color: i.status === 'closed' ? '#777' : '#b3261e' })
          .bindTooltip(el('span', `${i.reason} · ${i.reporter?.display_name ?? 'Senderista'}`)).addTo(incidentLayer)
      }
      const open = i.status !== 'closed'
      const context = open ? contextFor(i.id, i.expedition_id, i) : null
      const actions = el('div', '', { className: 'sos-acciones' })
      if (open && context) actions.append(...[missionButton(context, i)].filter(Boolean))
      if (i.status === 'sent') actions.append(el('button', 'Atender', { type: 'button', onclick: () => act(acknowledgeIncident, i.id) }))
      if (open) {
        actions.append(el('button', 'Cerrar', { type: 'button', onclick: () => act(closeIncident, i.id) }))
        actions.append(el('button', 'Seguir al grupo', { type: 'button', onclick: () => followExpedition(i).catch(e => say(e.message)) }))
      }
      const item = el('li', '', { className: `sos-incidente ${i.status}` })
      item.append(
        el('p', `${STATUS[i.status]} · ${i.reason}`, { className: 'sos-estado' }),
        el('p', `${i.reporter?.display_name ?? 'Senderista'} · ${when}`),
        el('p', `Ubicación: ${where} · Batería: ${i.battery_percent ?? '—'} %`),
      )
      item.append(...[context && contextBox(context), forecastBox(i), actions].filter(Boolean))
      return item
    }))
  }

  (injected ? Promise.resolve(injected) : loadServices()).then(loaded => {
    if (disposed) return
    services = loaded
    mountAccount($('sos-cuenta'), services.auth, async (user, profile) => {
      if (disposed) return
      stopIncidents?.()
      stopIncidents = null
      clearInterval(pollTimer)
      incidents = []
      late = []
      say('')
      if (!user) {
        say('Entra con una cuenta de rescatista para ver los SOS en tiempo real.')
        return render()
      }
      if (profile && profile.role !== 'rescuer') {
        say('Esta cuenta es de senderista: solo verás tus propios SOS y los de tu grupo. ' +
          'El rol rescatista se asigna desde Supabase (ver docs/GPS_BACKEND.md).')
      }
      stopIncidents = services.incidents.subscribeIncidents(() => refresh().then(pollOverdue))
      await refresh()
      await pollOverdue()
      pollTimer = setInterval(pollOverdue, OVERDUE_POLL_MS)
    })
  }, error => {
    if (!disposed) say(`El servicio de SOS no está disponible en este servidor (falta services/config.mjs o no hay conexión). ${error.message}`)
  })

  return () => {
    disposed = true
    clearInterval(pollTimer)
    stopIncidents?.()
    stopGroup?.()
    map.remove()
  }
}
