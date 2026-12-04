// Panel de SOS para rescatistas: cuenta, incidentes en tiempo real, pronóstico del modelo en el lugar y seguimiento
// del grupo. Lo usan tracking/sar-prueba.html y AndesSAR (#sar-sos). Devuelve una función que lo desmonta.
import { mountAccount } from './tracking-ui.mjs'
import { forecastAt } from '../services/weather.mjs'

const STATUS = { sent: 'Nuevo: sin atender', acknowledged: 'Atendido', closed: 'Cerrado' }
const VENDOR = new URL('../vendor/supabase.js', import.meta.url).href

// services/supabase.mjs necesita supabase-js (script clásico) ya cargado y services/config.mjs.
async function loadServices() {
  if (!globalThis.supabase) {
    await new Promise((resolve, reject) => document.head.append(Object.assign(document.createElement('script'),
      { src: VENDOR, onload: resolve, onerror: () => reject(new Error('No se pudo cargar vendor/supabase.js.')) })))
  }
  const [auth, incidents, expeditions] = await Promise.all([
    import('../services/auth.mjs'), import('../services/incidents.mjs'), import('../services/expeditions.mjs')])
  return { auth, incidents, expeditions }
}

const el = (tag, text, props = {}) => Object.assign(document.createElement(tag), { textContent: text ?? '', ...props })
const hour = iso => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
const n0 = v => Math.round(v)

// options.baseLayer(L) → capa base del mapa; options.bounds → encuadre inicial (si no, la Cordillera Blanca).
export function mountSosPanel(root, { L = globalThis.L, baseLayer, bounds } = {}) {
  root.classList.add('sos-panel')
  root.innerHTML = `
    <section id="sos-cuenta" class="sos-cuenta" aria-label="Cuenta"></section>
    <p id="sos-aviso" class="sos-aviso" role="status"></p>
    <div id="sos-mapa" class="sos-mapa"></div>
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

  let services = null, incidents = [], stopIncidents = null, stopGroup = null, disposed = false
  const forecasts = new Map() // id del incidente → pronóstico, error o carga en curso; se pide una vez

  async function refresh() {
    try {
      incidents = await services.incidents.listIncidents()
      if (!disposed) render()
    } catch (error) {
      say(`No se pudieron cargar los incidentes: ${error.message}`)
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

  // Última posición de cada integrante que comparte, en tiempo real, mientras el SOS esté abierto.
  async function followExpedition(incident) {
    const { subscribeGroupPositions, listGroupPositions } = services.expeditions
    stopGroup?.()
    groupLayer.clearLayers()
    const markers = new Map()
    const show = p => {
      const marker = markers.get(p.user_id) ?? L.circleMarker([0, 0], { radius: 7, color: '#7a1fa2' }).addTo(groupLayer)
      marker.setLatLng([p.latitude, p.longitude]).bindTooltip(`Integrante · ${new Date(p.recorded_at).toLocaleTimeString()}`)
      markers.set(p.user_id, marker)
    }
    stopGroup = subscribeGroupPositions(incident.expedition_id, show)
    for (const p of await listGroupPositions(incident.expedition_id)) show(p)
    if (incident.latitude !== null) map.setView([incident.latitude, incident.longitude], 15)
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

  function render() {
    const { acknowledgeIncident, closeIncident } = services?.incidents ?? {}
    incidentLayer.clearLayers()
    $('sos-abiertos').textContent = `(${incidents.filter(i => i.status !== 'closed').length} abiertos)`
    $('sos-incidentes').replaceChildren(...incidents.map(i => {
      const when = new Date(i.recorded_at).toLocaleString()
      const where = i.latitude === null ? 'sin ubicación' : `${i.latitude.toFixed(5)}, ${i.longitude.toFixed(5)} ± ${Math.round(i.accuracy_m ?? 0)} m`
      if (i.latitude !== null) {
        L.circleMarker([i.latitude, i.longitude], { radius: 9, color: i.status === 'closed' ? '#777' : '#b3261e' })
          .bindTooltip(`${i.reason} · ${i.reporter?.display_name ?? 'Senderista'}`).addTo(incidentLayer)
      }
      const actions = el('div', '', { className: 'sos-acciones' })
      if (i.status === 'sent') actions.append(el('button', 'Atender', { type: 'button', onclick: () => act(acknowledgeIncident, i.id) }))
      if (i.status !== 'closed') {
        actions.append(el('button', 'Cerrar', { type: 'button', onclick: () => act(closeIncident, i.id) }))
        actions.append(el('button', 'Seguir al grupo', { type: 'button', onclick: () => followExpedition(i).catch(e => say(e.message)) }))
      }
      const item = el('li', '', { className: `sos-incidente ${i.status}` })
      item.append(
        el('p', `${STATUS[i.status]} · ${i.reason}`, { className: 'sos-estado' }),
        el('p', `${i.reporter?.display_name ?? 'Senderista'} · ${when}`),
        el('p', `Ubicación: ${where} · Batería: ${i.battery_percent ?? '—'} %`),
      )
      item.append(...[forecastBox(i), actions].filter(Boolean))
      return item
    }))
  }

  loadServices().then(loaded => {
    if (disposed) return
    services = loaded
    mountAccount($('sos-cuenta'), services.auth, async (user, profile) => {
      if (disposed) return
      stopIncidents?.()
      stopIncidents = null
      incidents = []
      say('')
      if (!user) {
        say('Entra con una cuenta de rescatista para ver los SOS en tiempo real.')
        return render()
      }
      if (profile && profile.role !== 'rescuer') {
        say('Esta cuenta es de senderista: solo verás tus propios SOS y los de tu grupo. ' +
          'El rol rescatista se asigna desde Supabase (ver docs/GPS_BACKEND.md).')
      }
      stopIncidents = services.incidents.subscribeIncidents(refresh)
      await refresh()
    })
  }, error => {
    if (!disposed) say(`El servicio de SOS no está disponible en este servidor (falta services/config.mjs o no hay conexión). ${error.message}`)
  })

  return () => {
    disposed = true
    stopIncidents?.()
    stopGroup?.()
    map.remove()
  }
}
