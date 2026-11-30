import { compareDepartures } from './plan.mjs'

const main = document.querySelector('main')
const announcement = document.querySelector('#anuncio')
const routes = new Map()
const locale = 'es-PE'
const number = new Intl.NumberFormat(locale, { maximumFractionDigits: 1 })
const days = new Intl.DateTimeFormat(locale, {
  weekday: 'long', day: 'numeric', month: 'short', timeZone: 'America/Lima'
})
const times = new Intl.DateTimeFormat(locale, {
  hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'America/Lima'
})
const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`
const labelDay = day => days.format(new Date(`${day}T12:00:00-05:00`))
const km = value => `${number.format(value)} km`
const height = value => `${number.format(value)} m`
const duration = mins => `${Math.floor(mins / 60)} h${mins % 60 ? ` ${mins % 60} min` : ''}`
let map
let mark
let selected
let request
let forecast
let schedule = {}
let saved = new Set()
try {
  saved = new Set(JSON.parse(localStorage.getItem('senda:rutas')) || [])
} catch {
  // El catálogo sigue disponible cuando el navegador desactiva el almacenamiento.
}

function metrics(route) {
  return `<dl class="metrics">
    <div><dt>${icon('route')} Distancia</dt><dd>${km(route.distance)}</dd></div>
    <div><dt>${icon('up')} Desnivel</dt><dd>+${height(route.ascent)}</dd></div>
    <div><dt>${icon('clock')} Duración</dt><dd>${duration(route.minutes)}</dd></div>
  </dl>`
}

function routeCard(route, index) {
  return `<article class="route-card">
    <div class="card-photo">
      <img src="fotos/${route.id}.webp" alt="" loading="${index < 3 ? 'eager' : 'lazy'}" decoding="async">
      <span class="difficulty">${route.difficulty}</span>
    </div>
    <div class="card-body">
      <p class="place">${icon('pin')} ${route.area}</p>
      <h3>${route.name}</h3>
      ${metrics(route)}
      <a class="card-link" href="#ruta/${route.id}" aria-label="Ver ruta: ${route.name}">Ver ruta ${icon('arrow')}</a>
    </div>
  </article>`
}

function catalog(onlySaved) {
  const list = [...routes.values()].filter(route => !onlySaved || saved.has(route.id))
  if (onlySaved) {
    main.innerHTML = `<section class="catalog saved-view" aria-labelledby="page-title">
      <h1 id="page-title" tabindex="-1">Rutas guardadas</h1>
      ${list.length ? `<div class="cards">${list.map(routeCard).join('')}</div>` : `<div class="empty">
      ${icon('bookmark')}<p>Las rutas que guardes aparecerán aquí en este dispositivo.</p>
      <a class="button primary" href="#rutas">Explorar rutas ${icon('arrow')}</a></div>`}
    </section>`
    return
  }
  main.innerHTML = `<section class="hero" aria-labelledby="page-title">
    <div class="hero-copy">
      <p class="eyebrow">${icon('pin')} Áncash, Perú</p>
      <h1 id="page-title" tabindex="-1">Explora a tu ritmo.</h1>
      <p class="hero-description">Encuentra un sendero en los Andes y compara horarios con el pronóstico de montaña de BurrosMX.</p>
      <button class="button primary" data-action="catalog">Explorar rutas ${icon('arrow')}</button>
    </div>
    <figure class="hero-photo">
      <img src="fotos/laguna69.webp" alt="La Laguna 69 y las montañas que la rodean" fetchpriority="high">
      <figcaption>${icon('pin')} Laguna 69 · Cordillera Blanca</figcaption>
    </figure>
  </section>
  <section class="catalog" aria-labelledby="catalog-title">
    <div class="section-heading"><div><p class="eyebrow">01 / Elige un sendero</p><h2 id="catalog-title" tabindex="-1">Rutas de Áncash</h2></div>
      <span class="route-count">${list.length} recorridos · Ida y vuelta</span>
    </div>
    <div class="cards">${list.map(routeCard).join('')}</div>
  </section>`
}

function detail(route) {
  main.innerHTML = `<div class="route-view">
    <a class="back-link" href="#rutas">${icon('back')} Todas las rutas</a>
    <header class="route-heading">
      <div><p class="eyebrow">${icon('pin')} ${route.area}</p><h1 id="page-title" tabindex="-1">${route.name}</h1></div>
      <button class="button secondary save-button" aria-pressed="${saved.has(route.id)}" data-action="save">
        ${icon('bookmark')} Guardar ruta
      </button>
    </header>
    <div class="route-layout">
      <section class="map-panel panel" aria-labelledby="map-title">
        <div class="panel-header">
          <div><p class="eyebrow">02 / Revisa el recorrido</p><h2 id="map-title">Mapa del sendero</h2></div>
          <button class="icon-button" data-action="center" title="Centrar ruta" aria-label="Centrar ruta">${icon('target')}</button>
        </div>
        <div id="mapa" role="region" aria-label="Mapa interactivo de ${route.name}"></div>
        <div class="map-legend"><span><b class="way-key">A</b> Inicio</span><span><b class="way-key">B</b> Retorno</span>
          <span><i></i> Sendero de ida y vuelta</span></div>
      </section>
      <section class="route-summary panel" aria-labelledby="summary-title">
        <div class="summary-top"><h2 id="summary-title">En esta ruta</h2><span class="difficulty">${route.difficulty}</span></div>
        <p>${route.description}</p>
        ${metrics(route)}
        <dl class="trailheads">
          <div><dt><b class="way-key">A</b> Inicio</dt><dd>${route.origin}</dd></div>
          <div><dt><b class="way-key">B</b> Retorno</dt><dd>${route.destination}</dd></div>
        </dl>
        <button class="button primary plan-cta" data-action="planner" aria-controls="pronostico" aria-expanded="false">
          ${icon('cloud')} Planear con el clima ${icon('arrow')}
        </button>
        <a class="official" href="${route.official}" target="_blank" rel="noopener">Consultar acceso al sendero ${icon('up')}</a>
      </section>
    </div>
    <details class="profile-section panel">
      <summary><span>${icon('up')} Perfil de elevación</span><span class="summary-end">${height(route.highest)} máx. ${icon('down')}</span></summary>
      <div class="profile-body">${elevation(route)}</div>
    </details>
    <section id="pronostico" class="planner panel" hidden aria-labelledby="weather-title">
      <div class="panel-header">
        <div><p class="eyebrow">03 / Compara horarios</p><h2 id="weather-title" tabindex="-1">Planea tu salida</h2></div>
        <button class="button secondary close-planner" data-action="close">Cerrar</button>
      </div>
      <div class="weather-body">
        <fieldset class="mode-selector">
          <legend>Fuente del pronóstico</legend>
          <label><input type="radio" name="mode" value="vivo" checked> En vivo</label>
          <label><input type="radio" name="mode" value="historico"> Histórico · 15 jul 2024</label>
        </fieldset>
        <div id="weather-status" role="status" class="weather-status"></div>
        <div id="weather-result"></div>
      </div>
    </section>
    <div class="route-end">
      <button class="button secondary" data-action="gpx">${icon('download')} Descargar ruta GPX</button>
      <span>Distancia, desnivel y tiempo aproximados.</span>
    </div>
  </div>`
  drawMap(route)
}

function drawMap(route) {
  const path = route.track.map(([lon, lat]) => [lat, lon])
  const extent = L.latLngBounds(route.bounds)
  map = L.map('mapa', { zoomControl: false, scrollWheelZoom: false, zoomSnap: .25, maxZoom: 16 })
  map.attributionControl.setPrefix(false)
  map.attributionControl.addAttribution('<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap</a> · <a href="https://registry.opendata.aws/terrain-tiles/">Terrarium</a>')
  L.control.zoom({ position: 'topright', zoomInTitle: 'Acercar', zoomOutTitle: 'Alejar' }).addTo(map)
  L.control.scale({ imperial: false, position: 'bottomleft' }).addTo(map)
  L.imageOverlay(`mapas/${route.id}.webp`, extent, { alt: 'Relieve, curvas de nivel y caminos de la zona' }).addTo(map)
  L.polyline(path, { color: '#fffefa', weight: 9, opacity: .94, interactive: false }).addTo(map)
  L.polyline(path, { color: '#146448', weight: 5, opacity: 1, interactive: false }).addTo(map)
  const endpoints = [[path[0], 'A'], [path.at(-1), 'B']]
  endpoints.forEach(([position, label]) => {
    L.marker(position, { keyboard: false, interactive: false,
      icon: L.divIcon({ className: 'map-pin', html: label, iconSize: [28, 28], iconAnchor: [14, 14] })
    }).addTo(map)
  })
  map.fitBounds(path, { padding: [46, 44], animate: false })
  map.setMaxBounds(extent.pad(.18))
  map.setMinZoom(map.getBoundsZoom(extent, true) - 1)
}

function centerMap() {
  map?.fitBounds(selected.track.map(([lon, lat]) => [lat, lon]), { padding: [46, 44], animate: false })
}

function elevation(route) {
  const low = Math.floor(Math.min(...route.profile.map(p => p[2])) / 100) * 100
  const high = Math.ceil(route.highest / 100) * 100
  const range = Math.max(100, high - low)
  const total = route.profile.at(-1)[3]
  const coord = route.profile.map((point) => [100 * point[3] / total, 36 - 31 * (point[2] - low) / range])
  const line = coord.map(pair => pair.join(',')).join(' ')
  return `<p>Altitud del tramo de ida · ${km(total / 1000)}</p>
    <div class="chart"><div class="chart-axis" aria-hidden="true"><span>${height(high)}</span><span>${height(low)}</span></div>
      <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true">
        <path d="M0 6H100M0 21H100M0 36H100" stroke="#d0ded0" stroke-width=".3"/>
        <polygon points="0,40 ${line} 100,40" fill="#e0eddf"/>
        <polyline points="${line}" fill="none" stroke="#17644a" stroke-width="2" vector-effect="non-scaling-stroke"/>
      </svg>
    </div>
    <label class="profile-label" for="profile-position">Punto en el sendero</label>
    <input id="profile-position" type="range" min="0" max="${route.profile.length - 1}" value="0"
      aria-valuetext="Inicio: ${height(route.profile[0][2])}">
    <output id="profile-value" for="profile-position">Inicio · ${height(route.profile[0][2])} de altitud</output>`
}

function profilePoint(input) {
  const [lon, lat, alt, distance] = selected.profile[Number(input.value)]
  const text = `${km(distance / 1000)} desde el inicio · ${height(alt)} de altitud`
  input.setAttribute('aria-valuetext', text)
  document.querySelector('#profile-value').textContent = text
  if (mark) mark.setLatLng([lat, lon])
  else mark = L.circleMarker([lat, lon], { radius: 7, color: '#fff', weight: 3, fillColor: '#8f4219', fillOpacity: 1 }).addTo(map)
  if (!map.getBounds().contains([lat, lon])) map.panTo([lat, lon], { animate: false })
}

function downloadTrack(route) {
  const track = route.track.concat(route.track.slice(0, -1).reverse())
  const content = `<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="Senda · BurrosMX" xmlns="http://www.topografix.com/GPX/1/1">
<metadata><link href="https://www.openstreetmap.org/copyright"><text>© OpenStreetMap</text></link></metadata>
<trk><name>${route.name} (ida y vuelta)</name><trkseg>
${track.map(([lon, lat]) => `<trkpt lat="${lat}" lon="${lon}"/>`).join('\n')}
</trkseg></trk></gpx>`
  const url = URL.createObjectURL(new Blob([content], { type: 'application/gpx+xml' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `${route.id}.gpx`
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1_000)
}

async function loadWeather() {
  request?.abort()
  const active = request = new AbortController()
  const status = document.querySelector('#weather-status')
  const result = document.querySelector('#weather-result')
  const mode = document.querySelector('input[name=mode]:checked').value
  let failure = 'No se pudo contactar al servicio de pronóstico. Vuelve a intentarlo.'
  forecast = null
  schedule = {}
  result.replaceChildren()
  status.classList.remove('weather-error')
  status.textContent = 'Consultando el modelo BurrosMX… La primera consulta puede tardar unos segundos.'
  try {
    const response = await fetch(`api/pronostico/${selected.id}?modo=${mode}`, { signal: active.signal })
    const data = await response.json()
    if (!response.ok) {
      failure = data.error || 'El pronóstico no está disponible en este momento.'
      throw new Error(failure)
    }
    if (active.signal.aborted) return
    forecast = data
    status.textContent = mode === 'historico'
      ? 'Ejemplo histórico del 15 al 17 de julio de 2024. Estas condiciones corresponden a esas fechas.'
      : data.meta.aviso || `Pronóstico desde ${labelDay(data.meta.horas[0].slice(0, 10))}, ${data.meta.horas[0].slice(11, 16)} (Perú).`
    renderWeather()
  } catch {
    if (active.signal.aborted) return
    status.textContent = navigator.onLine
      ? failure
      : 'Estás sin conexión. El mapa y el sendero siguen disponibles.'
    status.classList.add('weather-error')
    result.innerHTML = `<button class="button secondary" data-action="retry">Volver a intentar</button>`
  }
}

function renderWeather() {
  const dateOptions = [...new Set(forecast.meta.horas.map(value => value.slice(0, 10)))]
  schedule.pace ??= '1'
  const minutes = Math.round(selected.minutes * Number(schedule.pace) / 5) * 5
  schedule.date ??= dateOptions.find(date => compareDepartures(forecast, minutes, date).length) ?? dateOptions[0]
  const options = compareDepartures(forecast, minutes, schedule.date)
  const best = options.reduce((winner, option) => !winner || option.exposure < winner.exposure ? option : winner, null)
  const current = options.find(option => option.hour === schedule.hour) ?? best
  schedule.hour = current?.hour
  document.querySelector('#weather-result').innerHTML = `
    <div class="schedule-controls">
      <label for="day">Día en Perú<select id="day">${dateOptions.map(date => `<option value="${date}"${date === schedule.date ? ' selected' : ''}>${labelDay(date)}</option>`).join('')}</select></label>
      <label for="pace">Ritmo estimado<select id="pace">
        ${[['.85', 'Ágil'], ['1', 'Habitual'], ['1.3', 'Pausado']].map(([value, name]) => `<option value="${value}"${value === schedule.pace ? ' selected' : ''}>${name}</option>`).join('')}
      </select></label>
      ${current ? `<label for="departure">Hora de salida<select id="departure">${options.map(option => `
        <option value="${option.hour}"${option === current ? ' selected' : ''}>${option.hour.slice(11, 16)}${option === best ? ' · menor exposición' : ''}</option>`).join('')}</select></label>` : ''}
    </div>
    ${current ? report(current, best, minutes) : '<p>No hay salidas de ida y vuelta en el horario de comparación para este día y ritmo.</p>'}
    <p class="small-note">Se comparan salidas desde las 06:00 con regreso hasta las 17:00. El índice pondera el frío y el viento previstos en el recorrido. Consulta lluvia, rayos, ráfagas y el estado del sendero antes de salir.</p>
    <details class="model-notes"><summary>Datos y límites del modelo</summary>
      <p>${forecast.meta.modo === 'historico' ? 'GFS oficial de la competencia.' : '<a href="https://open-meteo.com/en/docs/gfs-api">NOAA GFS vía Open-Meteo</a> sin ajuste de altitud, muestreado en la grilla de entrada de 0,25°.'}
      El ensamble BurrosMX usa ${forecast.meta.modelos} redes de ${forecast.meta.familias} familias para refinar el GFS a una grilla de 3 km.
      El terreno proviene de un modelo de elevación independiente. Cada punto del sendero usa su celda meteorológica más cercana.</p>
    </details>`
}

function report(current, best, minutes) {
  const compareRows = current.steps.filter((step, i, arr) => i % Math.max(1, Math.ceil(arr.length / 6)) === 0 || i === arr.length - 1)
  const notes = current === best ? 'Menor exposición estimada a frío y viento de las salidas disponibles.' : `Menor exposición estimada a las ${best.hour.slice(11, 16)}.`
  return `<div class="forecast-card">
      <div><h3>${current.hour.slice(11, 16)}–${times.format(current.end)} <span>· ${duration(minutes)} ida y vuelta</span></h3><p>${notes}</p></div>
      <dl class="weather-metrics">
        <div><dt>Temperatura mínima</dt><dd>${number.format(current.cold)} °C</dd></div>
        <div><dt>Viento máximo</dt><dd>${number.format(current.wind)} km/h</dd></div>
      </dl>
    </div>
    <details id="comparison" class="comparison"><summary>Comparar IA y GFS por tramo</summary>
      <p>Cada fila muestra condiciones estimadas a la hora de paso. Dentro de una misma celda de 3 km, la variación se debe a la hora.</p>
      <div class="compare-scroll" role="region" aria-label="Comparación meteorológica por tramo" tabindex="0">
        <table><caption>Valores a la hora de Perú. IA ≈ 3 km · GFS ≈ 27 km.</caption>
          <thead><tr><th scope="col">Punto y hora</th><th scope="col">IA</th><th scope="col">GFS</th></tr></thead>
          <tbody>${compareRows.map(step => `<tr>
            <th scope="row">${times.format(step.time)} · ${km(step.point[3] / 1000)}<small>${height(step.point[2])} de altitud</small></th>
            ${[step.ia, step.gfs].map(weather => `<td>${number.format(weather.temp)} °C<small>${number.format(weather.wind)} km/h · ${Math.round(weather.humidity)} % HR</small></td>`).join('')}
          </tr>`).join('')}</tbody>
        </table>
      </div>
    </details>`
}

function navigate(focus) {
  request?.abort()
  map?.remove()
  map = mark = undefined
  const hash = location.hash.slice(1)
  selected = routes.get(hash.startsWith('ruta/') ? hash.slice(5) : '')
  document.querySelectorAll('[data-nav]').forEach(link => {
    if (link.dataset.nav === (hash === 'guardadas' ? hash : 'rutas')) link.setAttribute('aria-current', 'page')
    else link.removeAttribute('aria-current')
  })
  document.title = selected ? `${selected.name} · Senda` : 'Senda · Senderismo en Áncash'
  if (selected) detail(selected)
  else catalog(hash === 'guardadas')
  if (focus) {
    window.scrollTo(0, 0)
    document.querySelector('#page-title').focus({ preventScroll: true })
  }
}

main.addEventListener('click', event => {
  const button = event.target.closest('[data-action]')
  if (!button) return
  switch (button.dataset.action) {
    case 'catalog':
      document.querySelector('#catalog-title').focus()
      break
    case 'center':
      centerMap()
      break
    case 'save': {
      const active = !saved.has(selected.id)
      if (active) saved.add(selected.id)
      else saved.delete(selected.id)
      button.setAttribute('aria-pressed', active)
      try {
        localStorage.setItem('senda:rutas', JSON.stringify([...saved]))
        announcement.textContent = active ? 'Ruta guardada.' : 'Ruta eliminada de guardadas.'
      } catch {
        announcement.textContent = active ? 'Ruta guardada durante esta sesión.' : 'Ruta eliminada de guardadas.'
      }
      break
    }
    case 'planner': {
      const planner = document.querySelector('#pronostico')
      button.setAttribute('aria-expanded', 'true')
      if (planner.hidden) {
        planner.hidden = false
        loadWeather()
      }
      document.querySelector('#weather-title').focus()
      break
    }
    case 'close':
      request?.abort()
      document.querySelector('#pronostico').hidden = true
      document.querySelector('.plan-cta').setAttribute('aria-expanded', 'false')
      document.querySelector('.plan-cta').focus()
      break
    case 'retry':
      document.querySelector('#weather-title').focus()
      loadWeather()
      break
    case 'gpx':
      downloadTrack(selected)
      break
  }
})

main.addEventListener('input', event => {
  if (event.target.id === 'profile-position') profilePoint(event.target)
})

main.addEventListener('change', event => {
  const { id, name, value } = event.target
  if (name === 'mode') loadWeather()
  if (['day', 'pace', 'departure'].includes(id)) {
    const wasOpen = document.querySelector('#comparison')?.open
    schedule[{ day: 'date', pace: 'pace', departure: 'hour' }[id]] = value
    renderWeather()
    if (wasOpen && document.querySelector('#comparison')) document.querySelector('#comparison').open = true
    document.getElementById(id)?.focus({ preventScroll: true })
  }
})

document.querySelector('.skip').addEventListener('click', event => {
  event.preventDefault()
  main.focus()
})

try {
  const response = await fetch('rutas.json')
  if (!response.ok) throw new Error('No se cargaron las rutas.')
  for (const route of await response.json()) routes.set(route.id, route)
  navigate(false)
  window.addEventListener('hashchange', () => navigate(true))
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(console.warn)
} catch {
  main.innerHTML = '<p role="alert" class="catalog-status">No se pudieron cargar las rutas. <button class="button secondary" id="reload">Recargar</button></p>'
  document.querySelector('#reload').addEventListener('click', () => location.reload())
}
