// «Cómo llegar y tu día»: estado de acceso, tramos en vehículo y a pie, tiempos según el ritmo y guía con GPS hasta el inicio.
// acceso.json trae los datos de cada destino (areaId); caminos.json, el trazado por carretera de cada tramo de ida
// (lo genera app/extraer_caminos_acceso.py). La guía compara tu posición con esos trazados sin salir del teléfono.
import { nearestOnTrack } from './tracking/navigation.mjs'

const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`
const number = new Intl.NumberFormat('es-PE', { maximumFractionDigits: 1 })
const MODES = {
  combi: ['Combi', 'bus'], bus: ['Bus', 'bus'], colectivo: ['Colectivo', 'car'],
  taxi: ['Taxi', 'car'], agencia: ['Van de agencia', 'van'], pie: ['A pie', 'walk']
}
export const PACES = { rapido: ['Rápido', 'subo sin parar', .8], normal: ['Normal', 'con pausas', 1], tranquilo: ['Tranquilo', 'primera vez', 1.3] }
export const HUARAZ = [-77.52894, -9.52999]  // Plaza de Armas, [lon, lat]
const REGION = [[-10.02, -77.96], [-8.87, -77.04]]  // ponytail: el mismo recuadro de region.json (teselas sin conexión)
const LIMA = 'Bus nocturno de unas 8 h (S/45–130) o vuelo a Anta de 1 h. Descansa 2 o 3 noches en Huaraz antes de subir.'
const DIN_NOTE = 'Horas estimadas con la regla DIN 33466. A más de 4,000 m todos vamos más lento.'
const ON_ROAD_M = 120      // a esta distancia del trazado se considera que vas por él
const AT_START_M = 150     // llegaste al inicio A
const NEAR_START_M = 1500  // ya caminas hacia la A
const ALIGHT_M = 1000      // aviso para bajar del vehículo
const URBAN_M = 3000       // radio de Huaraz desde la Plaza de Armas
const WALK_M_PER_MIN = 75  // en ciudad, con un 30 % extra sobre la línea recta

export const dur = mins => mins < 60 ? `${mins} min` : `${Math.floor(mins / 60)} h${mins % 60 ? ` ${mins % 60} min` : ''}`
export const clock = mins => `${Math.floor(mins / 60) % 24}:${String(mins % 60).padStart(2, '0')}`
const toMinutes = text => text.split(':').reduce((h, m) => h * 60 + Number(m))
const sum = (items, key = 'min') => items.reduce((total, item) => total + item[key], 0)

// Ventana para comparar salidas (compareDepartures): la llegada más temprana al inicio con el transporte de «Cómo
// llegar» y la hora límite para estar en el destino (limite menos el descanso). {} si la ruta no tiene datos de acceso.
export function startWindow(access) {
  const starts = (access?.opciones ?? []).map(option => toMinutes(option.salida) + sum(option.ida))
  return {
    ...(starts.length && { earliest: Math.min(...starts) }),
    ...(access?.limite && { turn: toMinutes(access.limite) - (access.descanso ?? 30) }),
  }
}
const distance = m => m < 1000 ? `${Math.round(m / 10) * 10} m` : `${number.format(m / 1000)} km`
const walkMinutes = m => Math.max(1, Math.round(m * 1.3 / WALK_M_PER_MIN))
const latLng = ([lon, lat]) => [lat, lon]

// Distancia en metros entre dos puntos [lon, lat].
export function metresBetween([lon1, lat1], [lon2, lat2]) {
  const rad = Math.PI / 180, dLat = (lat2 - lat1) * rad, dLon = (lon2 - lon1) * rad
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dLon / 2) ** 2
  return 2 * 6_371_000 * Math.asin(Math.sqrt(a))
}

// Caminos de acceso para el mapa de destinos: cada tramo de ida de caminos.json con su modo de acceso.json.
// kind 'vehiculo' (carretera desde Huaraz) o 'pie' (caminata hasta el inicio A). Sin modo conocido, se omite.
export function accessRoads(access = {}, roads = {}) {
  return Object.entries(roads).flatMap(([areaId, options]) => options.flatMap((legs, o) => legs.flatMap((leg, i) => {
    const item = access[areaId]?.opciones?.[o]?.ida?.[i]
    return item && leg.coords?.length > 1 ? [{ areaId, to: item.a, kind: item.modo === 'pie' ? 'pie' : 'vehiculo', coords: leg.coords }] : []
  })))
}

// DIN 33466: el mayor entre tiempo en plano y tiempo de desnivel, más la mitad del menor. Devuelve minutos.
export function din(km, up, down) {
  const flat = km / 4, climb = up / 300 + down / 500
  return 60 * (Math.max(flat, climb) + Math.min(flat, climb) / 2)
}

// Ida (subida) y vuelta (bajada) por el mismo trazado. route.ascent es el desnivel positivo de la ida.
export function walkTimes(route, factor = 1) {
  const km = route.profile.at(-1)[3] / 1000
  const net = route.profile.at(-1)[2] - route.profile[0][2]
  const loss = Math.max(0, route.ascent - net)
  const round5 = mins => Math.round(mins * factor / 5) * 5
  return { km, up: round5(din(km, route.ascent, loss)), down: round5(din(km, loss, route.ascent)) }
}

// Horas del día desde la salida: tramos de ida, subida, descanso, bajada y regreso.
export function dayPlan(access, option, walk) {
  const start = toMinutes(option.salida)
  const atStart = start + sum(option.ida)
  const atEnd = atStart + walk.up
  const leave = atEnd + (access.descanso ?? 30)
  const back = leave + walk.down
  const home = back + sum(option.vuelta)
  return { start, atStart, atEnd, leave, back, home, transport: sum(option.ida) + sum(option.vuelta),
    walk: walk.up + walk.down, day: home - start, late: leave > toMinutes(access.limite) }
}

// Metros recorridos sobre un trazado hasta el punto más cercano (nearestOnTrack).
export function alongTrack(coords, near) {
  let done = 0
  for (let i = 1; i < near.index; i++) done += metresBetween(coords[i - 1], coords[i])
  return near.index ? done + near.t * metresBetween(coords[near.index - 1], coords[near.index]) : 0
}

// Dónde estás respecto del camino al inicio A. me: [lon, lat]; legs: tramos de caminos.json para la opción elegida.
// context: { boarded: ya pasaste por el paradero, speed: m/s del GPS }. En la ciudad el vehículo recorre calles por
// donde también se camina, así que ahí solo cuentas como «en camino» si ya subiste o vas rápido.
export function guide(me, route, option, legs = [], context = {}) {
  const start = route.track[0]
  const toStart = metresBetween(me, start)
  if (toStart <= AT_START_M) return { kind: 'inicio', toStart, target: start }
  let best
  legs.forEach((leg, index) => {
    const near = nearestOnTrack(me, leg.coords)
    if (!best || near.distance < best.near.distance) best = { index, near }
  })
  const leg = best && legs[best.index], item = best && option.ida[best.index]
  const done = best ? alongTrack(leg.coords, best.near) : 0
  const atStop = best?.index === 0 && done < AT_START_M && item.modo !== 'pie' && !option.recojo
  const riding = item?.modo === 'pie' || context.boarded || (context.speed ?? 0) > 4 || metresBetween(me, HUARAZ) > URBAN_M
  if (best && best.near.distance <= ON_ROAD_M && (atStop || riding)) {
    const legLeft = Math.max(0, leg.metros - done)
    const later = option.ida.slice(best.index + 1)
    return {
      kind: atStop ? 'paradero' : 'camino',
      index: best.index, item, done, legLeft, total: sum(legs, 'metros'),
      left: legLeft + sum(legs.slice(best.index + 1), 'metros'),
      minutes: Math.round(item.min * legLeft / leg.metros) + sum(later),
      alight: item.modo !== 'pie' && legLeft <= ALIGHT_M, toStart, target: best.near.point
    }
  }
  if (toStart <= NEAR_START_M) return { kind: 'cerca', toStart, target: start }
  if (metresBetween(me, HUARAZ) > 80_000) return { kind: 'lejos', toStart }
  const stop = option.punto ? [option.punto[1], option.punto[0]] : legs[0]?.coords[0]
  return { kind: 'ciudad', toStart, toStop: stop && metresBetween(me, stop), target: stop }
}

// Seguimiento con el plan elegido aquí: la pantalla de GPS calcula con él la vuelta prevista que verá AndesSAR.
const trackingHref = (route, state, simulated) => `#seguimiento/${route.id}?${new URLSearchParams({
  ritmo: state.pace, opcion: state.option, ...(simulated && { simular: '' }) })}`

const mapsLink = ([lon, lat], text) =>
  `<a class="access-link" href="https://www.google.com/maps/dir/?api=1&destination=${lat},${lon}&travelmode=walking" target="_blank" rel="noopener">${text} ↗</a>`

function guideBody(route, option, state) {
  const { status, here, accuracy, simulated, guidance: g } = state
  if (status === 'buscando') return '<p class="day-note" role="status">Buscando tu ubicación…</p>'
  if (status !== 'ok') return `<p class="day-note" role="status">${status === 'denegado'
    ? 'Activa el permiso de ubicación del navegador para usar esta opción.' : 'No se pudo obtener tu ubicación. Prueba al aire libre.'}</p>`
  const chip = simulated ? '<span class="live-chip is-sim"><i></i>Simulación</span>'
    : `<span class="live-chip"><i></i>En vivo · precisión ${Math.round(accuracy)} m</span>`
  const headline = text => `${chip}<strong class="gps-headline" role="status">${text}</strong>`
  const startButton = `<a class="button primary" href="${trackingHref(route, state, simulated)}">${icon('target')} Empezar ruta con GPS y SOS</a>`
  const last = option.ida.at(-1).a
  switch (g.kind) {
    case 'inicio':
      return `${headline(`Llegaste al inicio: ${last}`)}<p class="day-note">Desde aquí, Senda sigue tu avance y te avisa si te desvías.</p>${startButton}`
    case 'cerca':
      return `${headline(`Estás a ${distance(g.toStart)} del inicio`)}
        <p class="day-note">Sigue la línea azul hasta la A, unos ${walkMinutes(g.toStart)} min a pie.</p>${mapsLink(route.track[0], 'Indicaciones a pie')}${startButton}`
    case 'paradero':
      return `${headline(`Estás en el paradero: ${option.origen}`)}
        <p class="day-note">Sube al ${MODES[g.item.modo][0].toLowerCase()} hacia ${g.item.a}. Son ${distance(g.legLeft)}, unos ${dur(g.item.min)}.</p>`
    case 'camino': {
      const progress = `<progress max="${Math.round(g.total)}" value="${Math.round(g.total - g.left)}" aria-label="Avance hacia el inicio"></progress>`
      if (g.alight) {
        return `${headline(`Prepárate para bajar: ${g.item.a} en ${distance(g.legLeft)}`)}${progress}
          <p class="access-late">${icon('alert')} ${g.index === option.ida.length - 1 ? 'Ahí empieza el sendero (A).' : `Ahí sigues ${MODES[option.ida[g.index + 1].modo][0].toLowerCase()}.`}</p>`
      }
      return `${headline(`${g.item.modo === 'pie' ? 'Caminas' : `Vas en ${MODES[g.item.modo][0].toLowerCase()}`} hacia ${g.item.a}`)}${progress}
        <p class="day-note">Faltan ${distance(g.left)} hasta el inicio, unos ${dur(Math.max(1, g.minutes))}. Te avisamos 1 km antes de bajar.</p>`
    }
    case 'lejos':
      return `${headline(`Estás a ${distance(g.toStart)} del inicio`)}<p class="day-note">Primero llega a Huaraz. ${LIMA}</p>`
    default:
      if (option.recojo) return `${headline(`Estás a ${distance(g.toStart)} del inicio`)}<p class="day-note">La agencia te recoge en tu hotel: no necesitas ir a un paradero.</p>`
      return `${headline(`Estás a ${distance(g.toStart)} del inicio`)}
        <p class="day-note">El paradero (${option.origen}) está a ${distance(g.toStop)}, unos ${walkMinutes(g.toStop)} min a pie. Sigue la línea azul.</p>
        ${mapsLink(g.target, 'Indicaciones a pie hasta el paradero')}`
  }
}

export function accessBanner(access) {
  if (!access?.aviso) return ''
  const { titulo, texto, enlace } = access.aviso
  return `<section class="access-alert is-${access.estado}" role="note">
    ${icon(access.estado === 'cerrada' ? 'ban' : 'alert')}
    <div><strong>${titulo}</strong><p>${texto}</p>
      <a href="${enlace.url}" target="_blank" rel="noopener">${enlace.texto} ↗</a></div>
  </section>`
}

export const accessChip = access => access?.estado === 'agencia' ? '<span class="status-chip is-agencia">Solo con agencia</span>'
  : access?.estado === 'cerrada' ? '<span class="status-chip is-cerrada">Cerrada</span>' : ''

export function accessLine(access) {
  if (!access?.resumen) return ''
  const { modo, texto } = access.resumen
  return `<p class="access-line${modo === 'cerrada' ? ' is-cerrada' : ''}">${icon(modo === 'cerrada' ? 'ban' : MODES[modo][1])} ${texto}</p>`
}

const stopItem = (time, node, name, note) => `<li class="day-stop"><span class="day-time">${time}</span>${node}
  <div><strong>${name}</strong>${note ? `<span class="day-note">${note}</span>` : ''}</div></li>`
const legItem = ({ modo, texto, nota }, label = MODES[modo][0]) => `<li class="day-leg"><span></span><span class="rail${modo === 'pie' ? ' is-walk' : ''}"></span>
  <div><span class="mode${modo === 'pie' ? ' is-walk' : ''}">${icon(MODES[modo][1])} ${label}</span><strong>${texto}</strong>${nota ? `<span class="day-note">${nota}</span>` : ''}</div></li>`
const dot = '<span class="day-dot"></span>'
const key = letter => `<b class="way-key">${letter}</b>`

function timeline(route, access, option, walk, plan, legs) {
  const steps = [stopItem(clock(plan.start), dot, option.origen, option.origenNota)]
  let time = plan.start
  option.ida.forEach((item, index) => {
    time += item.min
    const km = legs?.[index] ? ` · ${distance(legs[index].metros)}` : ''
    steps.push(legItem({ ...item, texto: `${item.texto}${km}` }))
    const last = index === option.ida.length - 1
    steps.push(stopItem(clock(time), last ? key('A') : dot, item.a, last ? `Aquí te deja ${item.modo === 'pie' ? 'el camino' : `el ${MODES[item.modo][0].toLowerCase()}`}: empiezas a caminar` : ''))
  })
  steps.push(legItem({ modo: 'pie', texto: `${dur(walk.up)} · ${number.format(walk.km)} km · +${route.ascent} m` }, 'A pie · subida'))
  steps.push(`<li class="day-stop${plan.late ? ' is-late' : ''}"><span class="day-time">${clock(plan.atEnd)}</span>${key('B')}
    <div><strong>${route.destination}</strong><span class="day-note">Descansas ${access.descanso ?? 30} min · sales a las ${clock(plan.leave)}</span></div></li>`)
  steps.push(legItem({ modo: 'pie', texto: `${dur(walk.down)} por el mismo sendero` }, 'A pie · bajada'))
  steps.push(stopItem(clock(plan.back), key('A'), option.ida.at(-1).a, 'Vuelves al vehículo'))
  time = plan.back
  for (const item of option.vuelta) {
    time += item.min
    steps.push(legItem(item))
    steps.push(stopItem(clock(time), dot, item.a))
  }
  return `<ol class="day-line">${steps.join('')}</ol>`
}

function segmented(name, label, items, current) {
  return `<div class="segmented" role="group" aria-label="${label}">${items.map(([value, text, small]) =>
    `<button type="button" data-${name}="${value}" aria-pressed="${value === current}">${text}${small ? `<small>${small}</small>` : ''}</button>`).join('')}</div>`
}

function body(route, access, state, legs) {
  const option = access.opciones[state.option]
  const walk = walkTimes(route, PACES[state.pace][2])
  const plan = dayPlan(access, option, walk)
  return `<div class="access-grid">
      <div class="access-main">
        <p class="access-label">¿A qué ritmo subes?</p>
        ${segmented('pace', 'Ritmo de caminata', Object.entries(PACES).map(([value, [name, hint]]) => [value, name, hint]), state.pace)}
        ${timeline(route, access, option, walk, plan, legs)}
      </div>
      <div class="access-side">
        <dl class="access-totals">
          <div><dt>Transporte</dt><dd>${dur(plan.transport)}</dd><dd>ida y vuelta</dd></div>
          <div><dt>A pie</dt><dd>${dur(plan.walk)}</dd><dd>subida y bajada</dd></div>
          <div class="is-day"><dt>Tu día</dt><dd>${dur(plan.day)}</dd><dd>de Huaraz a Huaraz</dd></div>
        </dl>
        ${plan.late ? `<p class="access-late" role="status">${icon('alert')} ${access.tarde}</p>` : ''}
        <div class="access-row">${icon('ticket')}<div><strong>Entrada: ${access.entrada}</strong><span class="day-note">${access.entradaNota}</span></div></div>
        ${access.extra ? `<div class="access-row">${icon('car')}<div><span class="day-note">${access.extra}</span></div></div>` : ''}
        <p class="day-note">${DIN_NOTE}</p>
        <div class="access-links">${access.enlaces.map(({ texto, url }) => `<a class="button secondary" href="${url}" target="_blank" rel="noopener">${texto} ↗</a>`).join('')}</div>
        <p class="access-tip">${icon('info')} ¿Vienes de Lima? ${LIMA}</p>
      </div>
    </div>`
}

export function closedSection(access, verified) {
  return `<section class="panel access" aria-labelledby="access-title">
    <div class="access-head"><h2 id="access-title">Estado del acceso</h2><span class="day-note">${icon('check')} Verificado el ${verified}</span></div>
    <ol class="access-history">${access.historial.map(([date, text]) => `<li><time>${date}</time><span>${text}</span></li>`).join('')}</ol>
    <p class="access-tip">${access.nota}</p>
    <div class="access-links">${access.enlaces.map(({ texto, url }) => `<a class="button secondary" href="${url}" target="_blank" rel="noopener">${texto} ↗</a>`).join('')}</div>
  </section>`
}

// Mapa de cómo llegar: teselas satelitales sin conexión, tramos en vehículo (punteado) y a pie, sendero y tu posición.
function createMap(element, route) {
  const map = L.map(element, { scrollWheelZoom: false, zoomSnap: .25, maxBounds: L.latLngBounds(REGION).pad(.05) })
  map.attributionControl.setPrefix(false)
  L.tileLayer('teselas/satelite/{z}/{x}/{y}.webp', { bounds: REGION, minZoom: 7, maxNativeZoom: 13, maxZoom: 16, noWrap: true,
    attribution: '<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap</a> · <a href="creditos.html#satelite">Sentinel-2</a>' }).addTo(map)
  const pin = (position, html, extra = '') => L.marker(latLng(position), { keyboard: false, interactive: false,
    icon: L.divIcon({ className: `map-pin${extra}`, html, iconSize: [26, 26], iconAnchor: [13, 13] }) })
  const paths = L.layerGroup().addTo(map), you = L.layerGroup().addTo(map)
  let fitted = false
  return {
    draw(option, legs) {
      paths.clearLayers()
      const all = [...route.track]
      legs.forEach((leg, index) => {
        const walk = option.ida[index].modo === 'pie'
        L.polyline(leg.coords.map(latLng), { color: '#fffefa', weight: 7, opacity: .85, interactive: false }).addTo(paths)
        L.polyline(leg.coords.map(latLng), { color: walk ? '#146448' : '#2b3a33', weight: 4, dashArray: walk ? null : '8 7', interactive: false }).addTo(paths)
        if (index < legs.length - 1) pin(leg.coords.at(-1), icon(MODES[option.ida[index + 1].modo][1]), ' is-stop').addTo(paths)
        all.push(...leg.coords)
      })
      L.polyline(route.track.map(latLng), { color: '#fffefa', weight: 8, interactive: false }).addTo(paths)
      L.polyline(route.track.map(latLng), { color: '#146448', weight: 5, interactive: false }).addTo(paths)
      if (legs.length) pin(legs[0].coords[0], icon(MODES[option.ida[0].modo][1]), ' is-stop').addTo(paths)
      pin(route.track[0], 'A').addTo(paths)
      pin(route.track.at(-1), 'B').addTo(paths)
      map.fitBounds(all.map(latLng), { padding: [24, 24], animate: false })
      fitted = false
    },
    locate(here, accuracy, target) {
      you.clearLayers()
      if (target) L.polyline([latLng(here), latLng(target)], { color: '#1d63c8', weight: 3, dashArray: '2 7', interactive: false }).addTo(you)
      L.circle(latLng(here), { radius: accuracy, color: '#1d63c8', weight: 1, fillOpacity: .12, interactive: false }).addTo(you)
      L.circleMarker(latLng(here), { radius: 7, color: '#fff', weight: 3, fillColor: '#1d63c8', fillOpacity: 1, interactive: false }).addTo(you)
      // La primera vez encuadra tu posición y el objetivo; después te sigue si sales del centro del mapa.
      if (!fitted) map.fitBounds([latLng(here), latLng(target ?? here)], { padding: [40, 40], maxZoom: 15, animate: false })
      else if (!map.getBounds().pad(-.2).contains(latLng(here))) map.panTo(latLng(here), { animate: false })
      fitted = true
    },
    clear() { you.clearLayers() },
    dispose() { map.remove() }
  }
}

// Punto a una fracción (0–1) de un trazado [lon, lat].
export function pointAt(coords, fraction) {
  const parts = coords.slice(1).map((point, i) => metresBetween(coords[i], point))
  let goal = fraction * parts.reduce((a, b) => a + b, 0)
  for (let i = 0; i < parts.length; i++) {
    if (goal <= parts[i] || i === parts.length - 1) {
      const t = parts[i] ? Math.min(1, goal / parts[i]) : 0
      return [coords[i][0] + t * (coords[i + 1][0] - coords[i][0]), coords[i][1] + t * (coords[i + 1][1] - coords[i][1])]
    }
    goal -= parts[i]
  }
  return coords[0]
}

// Monta el bloque de una ruta abierta. El ritmo también actualiza la métrica «Subida» del resumen ([data-walk-up]).
// Con ?simular en la URL, «Mi ubicación» recorre el trayecto (paradero → vehículo → inicio) sin GPS, para probar desde lejos.
export function mountAccess(root, route, access, verified, signal, paths = []) {
  const simulate = new URLSearchParams(location.search).has('simular')
  const state = { pace: 'normal', option: 0, gps: false, status: null, fraction: 0 }
  root.innerHTML = `<div class="access-head"><h2 id="access-title">Cómo llegar y tu día</h2>
      <span class="day-note">${icon('check')} Verificado el ${verified}</span></div>
    <div data-controls></div>
    <div class="gps-box" data-gps hidden></div>
    ${paths.length ? `<div class="access-map" data-map role="region" aria-label="Mapa de cómo llegar al inicio"></div>
    <p class="map-key"><span><i class="is-ride"></i> En vehículo</span><span><i class="is-walk"></i> A pie</span><span><i class="is-you"></i> Tú</span>
      <span>${icon('bus')} Paradero</span></p>` : ''}
    <div data-body></div>`
  const controls = root.querySelector('[data-controls]'), gpsBox = root.querySelector('[data-gps]'), content = root.querySelector('[data-body]')
  const mapView = paths.length && globalThis.L ? createMap(root.querySelector('[data-map]'), route) : null
  let watch, timer
  const option = () => access.opciones[state.option]
  const legs = () => paths[state.option] ?? []
  // Simulación: desde la Plaza de Armas camina al paradero (si lo hay) y sigue los tramos hasta la A.
  const simPath = () => [...(option().recojo || !option().punto ? [] : [HUARAZ]), ...legs().flatMap(leg => leg.coords), route.track[0]]
  gpsBox.innerHTML = `<div data-guide></div>${simulate ? `<div class="sim-control"><label for="sim-range">Simular el trayecto</label>
    <input id="sim-range" type="range" min="0" max="1000" value="0" data-sim>
    <button type="button" class="button secondary" data-play>Reproducir</button></div>` : ''}`
  const guideBox = gpsBox.querySelector('[data-guide]')

  const paintGps = () => {
    gpsBox.hidden = !state.gps
    if (!state.gps) return mapView?.clear()
    if (state.status === 'ok') {
      state.guidance = guide(state.here, route, option(), legs(), { boarded: state.boarded, speed: state.speed })
      if (state.guidance.kind === 'paradero') state.boarded = true
      if (state.guidance.kind !== 'lejos') mapView?.locate(state.here, state.accuracy, state.guidance.kind === 'camino' ? null : state.guidance.target)
    }
    guideBox.innerHTML = guideBody(route, option(), state)
    if (!simulate) return
    const range = gpsBox.querySelector('[data-sim]')
    if (document.activeElement !== range) range.value = Math.round(state.fraction * 1000)
    gpsBox.querySelector('[data-play]').textContent = timer ? 'Pausar' : 'Reproducir'
  }
  const setSim = fraction => {
    state.fraction = Math.max(0, Math.min(1, fraction))
    Object.assign(state, { status: 'ok', here: pointAt(simPath(), state.fraction), accuracy: 10, simulated: true })
    paintGps()
  }
  const paint = () => {
    controls.innerHTML = `${access.opciones.length > 1 ? segmented('option', 'Forma de llegar', access.opciones.map((item, index) => [String(index), item.nombre]), String(state.option)) : ''}
      ${simulate || 'geolocation' in navigator ? segmented('from', 'Punto de partida', [['huaraz', 'Desde Huaraz'], ['gps', `${icon('locate')} Mi ubicación`]], state.gps ? 'gps' : 'huaraz') : ''}`
    content.innerHTML = body(route, access, state, legs())
    const up = walkTimes(route, PACES[state.pace][2]).up
    document.querySelectorAll('[data-walk-up]').forEach(node => { node.textContent = dur(up) })
    document.querySelectorAll('[data-pace-name]').forEach(node => { node.textContent = `ritmo ${PACES[state.pace][0].toLowerCase()}` })
    document.querySelectorAll('a.track-cta').forEach(link => { link.href = trackingHref(route, state, simulate) })
  }
  const stop = () => {
    if (watch !== undefined) navigator.geolocation.clearWatch(watch)
    clearInterval(timer)
    watch = timer = undefined
    state.status = null
    state.boarded = false
  }
  const start = () => {
    if (simulate) return setSim(state.fraction)
    state.status = 'buscando'
    watch = navigator.geolocation.watchPosition(
      pos => { Object.assign(state, { status: 'ok', here: [pos.coords.longitude, pos.coords.latitude], accuracy: pos.coords.accuracy, speed: pos.coords.speed, simulated: false }); paintGps() },
      error => { state.status = error.code === 1 ? 'denegado' : 'error'; paintGps() },
      { enableHighAccuracy: true, maximumAge: 15_000, timeout: 30_000 })
  }

  root.addEventListener('click', event => {
    if (event.target.closest('[data-play]')) {
      if (timer) { clearInterval(timer); timer = undefined }
      else timer = setInterval(() => { setSim(state.fraction + .004); if (state.fraction >= 1) { clearInterval(timer); timer = undefined; paintGps() } }, 300)
      return paintGps()
    }
    const button = event.target.closest('button[data-pace], button[data-option], button[data-from]')
    if (!button) return
    const [name, value] = Object.entries(button.dataset)[0]
    if (name === 'pace') state.pace = value
    if (name === 'option') {
      state.option = Number(value)
      state.boarded = false
      mapView?.draw(option(), legs())
      if (simulate && state.gps) setSim(0)
    }
    if (name === 'from') {
      state.gps = value === 'gps'
      stop()
      if (state.gps) start()
    }
    paint()
    paintGps()
    root.querySelector(`[data-${name}="${value}"]`)?.focus()
  }, { signal })
  root.addEventListener('input', event => {
    if (event.target.matches('[data-sim]')) setSim(Number(event.target.value) / 1000)
  }, { signal })
  signal.addEventListener('abort', () => { stop(); mapView?.dispose() })
  paint()
  mapView?.draw(option(), legs())
}
