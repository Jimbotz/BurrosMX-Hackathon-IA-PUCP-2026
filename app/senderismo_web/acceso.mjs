// «Cómo llegar y tu día»: estado de acceso, tramos en vehículo y a pie, tiempos según el ritmo y la ubicación en vivo.
// Los datos viven en acceso.json, uno por destino (areaId), con fecha de verificación y fuentes.

const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`
const number = new Intl.NumberFormat('es-PE', { maximumFractionDigits: 1 })
const MODES = {
  combi: ['Combi', 'bus'], bus: ['Bus', 'bus'], colectivo: ['Colectivo', 'car'],
  taxi: ['Taxi', 'car'], agencia: ['Van de agencia', 'van'], pie: ['A pie', 'walk']
}
export const PACES = { rapido: ['Rápido', 'subo sin parar', .8], normal: ['Normal', 'con pausas', 1], tranquilo: ['Tranquilo', 'primera vez', 1.3] }
const HUARAZ = [-9.5279, -77.5278]
const LIMA = 'Bus nocturno de unas 8 h (S/45–130) o vuelo a Anta de 1 h. Descansa 2 o 3 noches en Huaraz antes de subir.'
const DIN_NOTE = 'Horas estimadas con la regla DIN 33466: 4 km/h en plano, 300 m/h de subida y 500 m/h de bajada. Rápido ×0.8 y tranquilo ×1.3. A más de 4,000 m todos vamos más lento.'

export const dur = mins => mins < 60 ? `${mins} min` : `${Math.floor(mins / 60)} h${mins % 60 ? ` ${mins % 60} min` : ''}`
export const clock = mins => `${Math.floor(mins / 60) % 24}:${String(mins % 60).padStart(2, '0')}`
const toMinutes = text => text.split(':').reduce((h, m) => h * 60 + Number(m))
const sum = legs => legs.reduce((total, leg) => total + leg.min, 0)
const distance = meters => meters < 1000 ? `${Math.round(meters / 10) * 10} m` : `${number.format(meters / 1000)} km`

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

function meters([lat1, lon1], [lat2, lon2]) {
  const rad = Math.PI / 180, dLat = (lat2 - lat1) * rad, dLon = (lon2 - lon1) * rad
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dLon / 2) ** 2
  return 2 * 6_371_000 * Math.asin(Math.sqrt(a))
}

const mapsLink = ([lat, lon], text) =>
  `<a class="access-link" href="https://www.google.com/maps/dir/?api=1&destination=${lat},${lon}&travelmode=walking" target="_blank" rel="noopener">${text} ↗</a>`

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

const stop = (time, node, name, note) => `<li class="day-stop"><span class="day-time">${time}</span>${node}
  <div><strong>${name}</strong>${note ? `<span class="day-note">${note}</span>` : ''}</div></li>`
const leg = ({ modo, texto, nota }, label = MODES[modo][0]) => `<li class="day-leg"><span></span><span class="rail${modo === 'pie' ? ' is-walk' : ''}"></span>
  <div><span class="mode${modo === 'pie' ? ' is-walk' : ''}">${icon(MODES[modo][1])} ${label}</span><strong>${texto}</strong>${nota ? `<span class="day-note">${nota}</span>` : ''}</div></li>`
const dot = '<span class="day-dot"></span>'
const key = letter => `<b class="way-key">${letter}</b>`

function timeline(route, access, option, walk, plan) {
  const steps = [stop(clock(plan.start), dot, option.origen, option.origenNota)]
  let time = plan.start
  option.ida.forEach((item, index) => {
    time += item.min
    steps.push(leg(item))
    const last = index === option.ida.length - 1
    steps.push(stop(clock(time), last ? key('A') : dot, item.a, last ? 'Empiezas a caminar' : ''))
  })
  steps.push(leg({ modo: 'pie', texto: `${dur(walk.up)} · ${number.format(walk.km)} km · +${route.ascent} m` }, 'A pie · subida'))
  steps.push(`<li class="day-stop${plan.late ? ' is-late' : ''}"><span class="day-time">${clock(plan.atEnd)}</span>${key('B')}
    <div><strong>${route.destination}</strong><span class="day-note">Descansas ${access.descanso ?? 30} min · sales a las ${clock(plan.leave)}</span></div></li>`)
  steps.push(leg({ modo: 'pie', texto: `${dur(walk.down)} por el mismo sendero` }, 'A pie · bajada'))
  steps.push(stop(clock(plan.back), key('A'), option.ida.at(-1).a, 'Vuelves al vehículo'))
  time = plan.back
  for (const item of option.vuelta) {
    time += item.min
    steps.push(leg(item))
    steps.push(stop(clock(time), dot, item.a))
  }
  return `<ol class="day-line">${steps.join('')}</ol>`
}

function segmented(name, label, items, current) {
  return `<div class="segmented" role="group" aria-label="${label}">${items.map(([value, text, small]) =>
    `<button type="button" data-${name}="${value}" aria-pressed="${value === current}">${text}${small ? `<small>${small}</small>` : ''}</button>`).join('')}</div>`
}

function gpsBody(route, option, fix) {
  if (!fix) return ''
  if (fix.status === 'buscando') return '<p class="day-note" role="status">Buscando tu ubicación…</p>'
  if (fix.status !== 'ok') return `<p class="day-note" role="status">${fix.status === 'denegado'
    ? 'Activa el permiso de ubicación del navegador para usar esta opción.' : 'No se pudo obtener tu ubicación. Prueba al aire libre.'}</p>`
  const me = [fix.pos.coords.latitude, fix.pos.coords.longitude]
  const start = [route.track[0][1], route.track[0][0]]
  const toStart = meters(me, start)
  const live = `<span class="live-chip"><i></i>En vivo · precisión ${Math.round(fix.pos.coords.accuracy)} m</span>`
  if (toStart < 1500) {
    return `${live}<strong class="gps-headline" role="status">Estás a ${distance(toStart)} del inicio</strong>
      <p class="day-note">Camina hasta la A. Desde ahí, Senda sigue tu avance y te avisa si te desvías.</p>
      ${mapsLink(start, 'Indicaciones a pie')}
      <a class="button primary" href="tracking/prueba.html#${route.id}">${icon('target')} Empezar ruta con GPS y SOS</a>`
  }
  const headline = `${live}<strong class="gps-headline" role="status">Estás a ${distance(toStart)} del inicio</strong>`
  if (meters(me, HUARAZ) > 80_000) return `${headline}<p class="day-note">Primero llega a Huaraz. ${LIMA}</p>`
  if (option.recojo) return `${headline}<p class="day-note">La agencia te recoge en tu hotel: no necesitas ir a un paradero.</p>`
  if (!option.punto) return headline
  const toStop = meters(me, option.punto)
  return `${headline}<p class="day-note">El paradero (${option.origen}) está a ${distance(toStop)} de ti, unos ${Math.max(1, Math.round(toStop * 1.3 / 75))} min a pie.</p>
    ${mapsLink(option.punto, 'Indicaciones a pie hasta el paradero')}`
}

function openBody(route, access, state) {
  const option = access.opciones[state.option]
  const walk = walkTimes(route, PACES[state.pace][2])
  const plan = dayPlan(access, option, walk)
  return `<div class="access-head"><h2 id="access-title">Cómo llegar y tu día</h2>
      <span class="day-note">${icon('check')} Verificado el ${state.verified}</span></div>
    ${access.opciones.length > 1 ? segmented('option', 'Forma de llegar', access.opciones.map((item, index) => [String(index), item.nombre]), String(state.option)) : ''}
    ${'geolocation' in globalThis.navigator ? segmented('from', 'Punto de partida', [['huaraz', 'Desde Huaraz'], ['gps', `${icon('locate')} Mi ubicación`]], state.gps ? 'gps' : 'huaraz') : ''}
    <div class="gps-box" data-gps ${state.gps ? '' : 'hidden'}></div>
    <div class="access-grid">
      <div class="access-main">
        <p class="access-label">¿A qué ritmo subes?</p>
        ${segmented('pace', 'Ritmo de caminata', Object.entries(PACES).map(([value, [name, hint]]) => [value, name, hint]), state.pace)}
        ${timeline(route, access, option, walk, plan)}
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

// Monta el bloque de una ruta abierta. El ritmo también actualiza la métrica «Subida» del resumen ([data-walk-up]).
export function mountAccess(root, route, access, verified, signal) {
  const state = { pace: 'normal', option: 0, gps: false, verified }
  let watch, fix
  const paintGps = () => {
    const box = root.querySelector('[data-gps]')
    if (box) box.innerHTML = gpsBody(route, access.opciones[state.option], fix)
  }
  const paint = () => {
    root.innerHTML = openBody(route, access, state)
    paintGps()
    const up = walkTimes(route, PACES[state.pace][2]).up
    document.querySelectorAll('[data-walk-up]').forEach(node => { node.textContent = dur(up) })
    document.querySelectorAll('[data-pace-name]').forEach(node => { node.textContent = `ritmo ${PACES[state.pace][0].toLowerCase()}` })
  }
  const stop = () => {
    if (watch !== undefined) navigator.geolocation.clearWatch(watch)
    watch = fix = undefined
  }
  const start = () => {
    if (watch !== undefined) return
    fix = { status: 'buscando' }
    watch = navigator.geolocation.watchPosition(
      pos => { fix = { status: 'ok', pos }; paintGps() },
      error => { fix = { status: error.code === 1 ? 'denegado' : 'error' }; paintGps() },
      { enableHighAccuracy: true, maximumAge: 15_000, timeout: 30_000 })
  }
  root.addEventListener('click', event => {
    const button = event.target.closest('button[data-pace], button[data-option], button[data-from]')
    if (!button) return
    const [name, value] = Object.entries(button.dataset)[0]
    if (name === 'pace') state.pace = value
    if (name === 'option') state.option = Number(value)
    if (name === 'from') {
      state.gps = value === 'gps'
      if (state.gps) start()
      else stop()
    }
    paint()
    root.querySelector(`[data-${name}="${value}"]`)?.focus()
  }, { signal })
  signal.addEventListener('abort', stop)
  paint()
}
