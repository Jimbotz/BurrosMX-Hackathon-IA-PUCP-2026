import { compareDepartures } from './plan.mjs'
import { fetchForecast, heading, mountExplorer, mountRanking, optionsFor, sourceField } from './secciones.mjs'
import { downloadGpx, roundTrip } from './trazado.mjs'
import { composerMarkup, mountComposer } from './combinar.mjs'
import { renderProfiles } from './perfiles.mjs'
import { renderSarHome, renderSarMissions, renderSarMore, renderSarSos } from './sar/index.mjs'
import { isSarPage, createHashGuard } from './sar/navigation.mjs'
import { mountSearchMap } from './sar/search-map.mjs'
import { mountOperationalWindows } from './sar/operational-windows-ui.mjs'
import { mountEquipment } from './sar/equipment-ui.mjs'
import { mountSarReport } from './sar/report-ui.mjs'
let disposeSarMap
const sarHashGuard = createHashGuard(location.hash)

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
let comparisonMap
let mark
let terrain
let mapMode = '3d'
let lastRoute = 'churup'
let selected
let request
let rankingRequest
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
      <img src="fotos/${route.areaId}.webp" alt="" loading="${index < 3 ? 'eager' : 'lazy'}" decoding="async">
      <span class="difficulty">${route.difficulty}</span>
    </div>
    <div class="card-body">
      <p class="place">${icon('pin')} ${route.area}</p>
      <h3>${route.name}${route.id !== route.areaId ? ` <small>· ${route.wayName}</small>` : ''}</h3>
      ${metrics(route)}
      <a class="card-link" href="#ruta/${route.id}" aria-label="Ver ruta: ${route.name}">Ver ruta ${icon('arrow')}</a>
    </div>
  </article>`
}

const destinations = () => [...routes.values()].filter(route => route.areaId === route.id)
const variantsOf = route => [...routes.values()].filter(item => item.areaId === route.areaId)

function catalog(onlySaved) {
  const list = onlySaved ? [...routes.values()].filter(route => saved.has(route.id)) : destinations()
  if (onlySaved) {
    main.innerHTML = `<section class="catalog saved-view" aria-labelledby="page-title">
      <h1 id="page-title" tabindex="-1">Expediciones guardadas</h1>
      ${list.length ? `<div class="cards">${list.map(routeCard).join('')}</div>` : `<div class="empty">
      ${icon('bookmark')}<p>Las rutas que guardes aparecerán aquí en este dispositivo.</p>
      <a class="button primary" href="#rutas">Explorar rutas ${icon('arrow')}</a></div>`}
    </section>`
    return
  }
  main.innerHTML = `${heading('Rutas de Áncash', 'Elige un destino para ver su sendero y sus variantes cartografiadas.', '01 / Elige un sendero')}
    <section class="catalog catalog-only" aria-label="Destinos">
      <p class="route-count">${list.length} destinos · Ida y vuelta</p>
      <div class="cards">${list.map(routeCard).join('')}</div>
    </section>`
}

function home() {
  main.innerHTML = `<section class="hero" aria-labelledby="page-title">
    <div class="hero-copy">
      <p class="eyebrow">${icon('pin')} Áncash, Perú</p>
      <h1 id="page-title" tabindex="-1">Explora a tu ritmo.</h1>
      <p class="hero-description">Encuentra un sendero en los Andes y compara horarios con el pronóstico de montaña de BurrosMX.</p>
      <div class="hero-actions">
        <a class="button primary" href="#ventanas">Comparar hoy ${icon('arrow')}</a>
        <a class="button secondary" href="#rutas">Explorar rutas</a>
      </div>
    </div>
    <figure class="hero-photo">
      <img src="fotos/laguna69.webp" alt="La Laguna 69 y las montañas que la rodean" fetchpriority="high">
      <figcaption>${icon('pin')} Laguna 69 · Cordillera Blanca</figcaption>
    </figure>
  </section>
  <section class="catalog" aria-labelledby="catalog-title">
    <div class="section-heading"><h2 id="catalog-title">Rutas de Áncash</h2>
      <a class="button secondary" href="#rutas">Ver las ${destinations().length} rutas ${icon('arrow')}</a>
    </div>
    <div class="cards">${destinations().slice(0, 3).map(routeCard).join('')}</div>
  </section>`
}

function detail(route, planning, regional) {
  const variants = variantsOf(route)
  main.innerHTML = `<div class="route-view">
    ${planning ? `<p class="eyebrow planning-label">Planificador de rutas</p><div class="planning-tools"><div class="field route-picker">
      <label for="plan-destino">Destino</label><select id="plan-destino">${optionsFor(destinations(), route.areaId)}</select></div>
      <a class="button secondary" href="#combinar/${route.id}">${icon('route')} Combinar rutas</a></div>` : `<a class="back-link" href="#rutas">${icon('back')} Todas las rutas</a>`}
    <header class="route-heading">
      <div><p class="eyebrow">${icon('pin')} ${route.area}</p><h1 id="page-title" tabindex="-1">${route.name}</h1></div>
      <button class="button secondary save-button" aria-pressed="${saved.has(route.id)}" data-action="save">
        ${icon('bookmark')} Guardar ruta
      </button>
    </header>
    <div class="route-layout">
      <section class="map-panel panel" aria-labelledby="map-title" data-regional="${regional}">
        <div class="panel-header">
          <div><p class="eyebrow">02 / Revisa el recorrido</p><h2 id="map-title">Mapa del sendero</h2></div>
          <div class="map-tools">
            <div class="map-toggle" role="group" aria-label="Vista del mapa">
              <button data-action="map-3d" aria-pressed="${mapMode === '3d'}">3D</button>
              <button data-action="map-2d" aria-pressed="${mapMode === '2d'}">2D</button>
            </div>
            <button class="icon-button" data-action="center" title="Centrar ruta" aria-label="Centrar ruta">${icon('target')}</button>
          </div>
        </div>
        <div class="map-stage">
          <div id="mapa" role="region" aria-label="Mapa interactivo de ${route.name}"></div>
          <div class="terrain-panel" hidden>
            <div id="relieve" role="region" aria-label="Relieve tridimensional de ${route.name}"></div>
            <p class="terrain-status" role="status">Cargando relieve satelital…</p>
            <div class="terrain-actions" role="group" aria-label="Controles de relieve">
              <button data-action="zoom-in" aria-label="Acercar relieve">+</button><button data-action="zoom-out" aria-label="Alejar relieve">−</button>
              <button data-action="rotate-map" aria-label="Girar relieve">↻</button>
            </div>
            <p class="map-attribution"><a href="https://www.openstreetmap.org/copyright">© OpenStreetMap</a> · <a href="creditos.html#satelite" data-map-imagery>Sentinel-2 · 10 m/px</a></p>
          </div>
        </div>
        <div class="map-footer"><div class="map-legend"><span><b class="way-key">A</b> Inicio</span><span><b class="way-key">B</b> Retorno</span>
          <span><i></i> Trazado seleccionado</span>${variants.length > 1 ? '<span><i class="alt-line"></i> Otra variante</span>' : ''}</div>
          <button class="button secondary" data-action="view-region" ${mapMode === '2d' ? 'hidden' : ''}>Ver toda la zona</button></div>
      </section>
      <section class="route-summary panel" aria-labelledby="summary-title">
        <div class="summary-top"><h2 id="summary-title">En esta ruta</h2><span class="difficulty">${route.difficulty}</span></div>
        <p>${route.description}</p>
        ${variants.length > 1 ? `<div class="field"><label for="variant">Trazado</label>
          <select id="variant">${variants.map(item => `<option value="${item.id}"${route.id === item.id ? ' selected' : ''}>${item.wayName}</option>`).join('')}</select>
          </div><p class="variant-note">${route.wayNote}</p>` : ''}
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
    ${planning ? `<section id="destino-opciones" class="panel sectional-panel" aria-labelledby="destino-title">
      <h2 id="destino-title">Alternativas hacia el mismo destino</h2>
      ${variants.length > 1 ? `<p>Los dos trazados parten de ${route.origin} y llegan al mismo punto.</p>
        <button class="button secondary" data-action="rank-destination">Comparar alternativas de hoy ${icon('arrow')}</button>
        <div id="rank-destination" hidden>${sourceField('destino-fuente')}<p role="status" class="weather-status"></p><div data-ranking></div></div>` :
        '<p>Hay un solo trazado verificado hasta este destino. Puedes comparar los demás destinos en Ventanas.</p><a class="button secondary" href="#ventanas">Comparar destinos</a>'}
    </section>` : `<a class="button secondary planner-link" href="#planificador/${route.id}">${icon('route')} Abrir en el planificador</a>`}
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
    <details class="panel profile-section gps-help">
      <summary><span>${icon('download')} Llevar la ruta en un GPS</span><span class="summary-end">Opcional ${icon('down')}</span></summary>
      <div class="profile-body"><p>Un GPX guarda el trazado para abrirlo en otra app o en un reloj compatible. Puedes usar Senda directamente desde el mapa.</p>
      <button class="button secondary" data-action="gpx">${icon('download')} Descargar recorrido en GPX</button></div>
    </details>
  </div>`
  switchMap(mapMode)
}

function drawMap(route, target = 'mapa', interactive = true) {
  const path = route.track.map(([lon, lat]) => [lat, lon])
  const extent = L.latLngBounds(route.bounds)
  const surface = L.map(target, {
    zoomControl: false, scrollWheelZoom: false, zoomSnap: .25, maxZoom: 16,
    keyboard: interactive, attributionControl: interactive, dragging: interactive
  })
  if (interactive) {
    surface.attributionControl.setPrefix(false)
    surface.attributionControl.addAttribution('<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap</a> · <a href="https://registry.opendata.aws/terrain-tiles/">Terrarium</a>')
    L.control.zoom({ position: 'topleft', zoomInTitle: 'Acercar', zoomOutTitle: 'Alejar' }).addTo(surface)
    L.control.scale({ imperial: false, position: 'bottomleft' }).addTo(surface)
  }
  L.imageOverlay(`mapas/${route.areaId}.webp`, extent, { alt: 'Relieve, curvas de nivel y caminos de la zona' }).addTo(surface)
  for (const alternative of variantsOf(route)) {
    if (alternative.id === route.id) continue
    L.polyline(alternative.track.map(([lon, lat]) => [lat, lon]), { color: '#965018', weight: 4, opacity: .9, dashArray: '7 5', interactive: false }).addTo(surface)
  }
  L.polyline(path, { color: '#fffefa', weight: 9, opacity: .94, interactive: false }).addTo(surface)
  L.polyline(path, { color: '#146448', weight: 5, opacity: 1, interactive: false }).addTo(surface)
  const endpoints = [[path[0], 'A'], [path.at(-1), 'B']]
  endpoints.forEach(([position, label]) => {
    L.marker(position, { keyboard: false, interactive: false,
      icon: L.divIcon({ className: 'map-pin', html: label, iconSize: [28, 28], iconAnchor: [14, 14] })
    }).addTo(surface)
  })
  surface.fitBounds(path, { padding: [46, 44], animate: false })
  surface.setMaxBounds(extent.pad(.18))
  surface.setMinZoom(surface.getBoundsZoom(extent, true) - 1)
  return surface
}

function centerMap() {
  if (mapMode === '3d' && terrain) terrain.reset()
  else map?.fitBounds(selected.track.map(([lon, lat]) => [lat, lon]), { padding: [46, 44], animate: false })
}

async function switchMap(mode) {
  mapMode = mode
  const panel = main.querySelector('.terrain-panel')
  const canvas = panel.querySelector('#relieve')
  const mapElement = main.querySelector('#mapa')
  const route = selected
  panel.hidden = mode === '2d'
  mapElement.hidden = mode === '3d'
  main.querySelector('[data-action=view-region]').hidden = mode === '2d'
  for (const view of ['3d', '2d']) {
    main.querySelector(`[data-action="map-${view}"]`).setAttribute('aria-pressed', String(mode === view))
  }
  if (mode === '2d') {
    if (!map) map = drawMap(route)
    map.invalidateSize()
    centerMap()
    return
  }
  if (terrain) {
    terrain.resize()
    return
  }
  if (canvas.dataset.terrainLoading) return
  canvas.dataset.terrainLoading = 'true'
  try {
    const { openTerrain } = await import('./terreno.mjs')
    const instance = await openTerrain(canvas, route, [...routes.values()], {
      region: main.querySelector('[data-regional]').dataset.regional === 'true',
      onPanDetail: () => { panel.querySelector('[data-map-imagery]').textContent = 'Sentinel-2 · INPE' }
    })
    if (!canvas.isConnected || selected !== route) {
      instance?.dispose()
      return
    }
    terrain = instance
    panel.querySelector('.terrain-status').hidden = true
  } catch {
    if (!canvas.isConnected || selected !== route) return
    await switchMap('2d')
    announcement.textContent = 'El relieve 3D requiere WebGL. Se abrió el mapa 2D.'
  } finally {
    delete canvas.dataset.terrainLoading
  }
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
  if (mapMode === '3d') {
    terrain?.inspect([lon, lat])
    return
  }
  if (!map) return
  if (mark) mark.setLatLng([lat, lon])
  else mark = L.circleMarker([lat, lon], { radius: 7, color: '#fff', weight: 3, fillColor: '#8f4219', fillOpacity: 1 }).addTo(map)
  if (!map.getBounds().contains([lat, lon])) map.panTo([lat, lon], { animate: false })
}

function compose(routeId) {
  const all = [...routes.values()]
  main.innerHTML = `<a class="back-link" href="#planificador/${routeId}">${icon('back')} Planificador</a>
    ${heading('Combinar rutas', 'Explora toda la zona, coloca varias caminatas en un plan o conecta puntos del mismo sendero.', 'Planificador de rutas')}
    <div id="compose">${composerMarkup(all)}</div>`
  const active = request = new AbortController()
  mountComposer(main.querySelector('#compose'), all, routeId, active.signal)
}

async function loadWeather(preset = {}) {
  request?.abort()
  const active = request = new AbortController()
  const status = document.querySelector('#weather-status')
  const result = document.querySelector('#weather-result')
  const mode = document.querySelector('input[name=mode]:checked').value
  const failure = 'No se pudo contactar al servicio de pronóstico. Vuelve a intentarlo.'
  forecast = null
  schedule = preset
  result.replaceChildren()
  status.classList.remove('weather-error')
  status.textContent = 'Consultando el modelo BurrosMX… La primera consulta puede tardar unos segundos.'
  try {
    const data = await fetchForecast(selected.id, mode, active.signal)
    if (active.signal.aborted) return
    forecast = data
    status.textContent = mode === 'historico'
      ? 'Ejemplo histórico del 15 al 17 de julio de 2024. Estas condiciones corresponden a esas fechas.'
      : data.meta.aviso || `Pronóstico desde ${labelDay(data.meta.horas[0].slice(0, 10))}, ${data.meta.horas[0].slice(11, 16)} (Perú).`
    renderWeather()
  } catch (error) {
    if (active.signal.aborted) return
    status.textContent = navigator.onLine
      ? (error instanceof TypeError ? failure : error.message)
      : 'Estás sin conexión. El mapa y el sendero siguen disponibles.'
    status.classList.add('weather-error')
    result.innerHTML = `<button class="button secondary" data-action="retry">Volver a intentar</button>`
  }
}

function renderWeather() {
  const dateOptions = [...new Set(forecast.meta.horas.map(value => value.slice(0, 10)))]
  if (!['.85', '1', '1.3'].includes(schedule.pace)) schedule.pace = '1'
  const minutes = Math.round(selected.minutes * Number(schedule.pace) / 5) * 5
  if (!dateOptions.includes(schedule.date)) {
    schedule.date = dateOptions.find(date => compareDepartures(forecast, minutes, date).length) ?? dateOptions[0]
  }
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
  const full = location.hash.startsWith('#informe/')
  const params = new URLSearchParams({ modo: forecast.meta.modo, dia: schedule.date, ritmo: schedule.pace, salida: current.hour })
  return `<div class="forecast-card">
      <div><h3>${current.hour.slice(11, 16)}–${times.format(current.end)} <span>· ${duration(minutes)} ida y vuelta</span></h3><p>${notes}</p></div>
      <dl class="weather-metrics">
        <div><dt>Temperatura mínima</dt><dd>${number.format(current.cold)} °C</dd></div>
        <div><dt>Viento máximo</dt><dd>${number.format(current.wind)} km/h</dd></div>
      </dl>
    </div>
    ${full ? '' : `<a class="button secondary expedition-link" href="#informe/${selected.id}?${params}">Abrir informe de la expedición ${icon('arrow')}</a>`}
    <details id="comparison" class="comparison" ${full ? 'open' : ''}><summary>Comparar IA y GFS por tramo</summary>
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

function expedition(route, params) {
  const historical = params.get('modo') === 'historico'
  main.innerHTML = `<a class="back-link" href="#planificador/${route.id}">${icon('back')} Planificador</a>
    ${heading('Informe de expedición', route.name, route.area)}
    <div class="report-grid">
      <section class="panel sectional-panel"><h2>Recorrido</h2>${metrics(route)}
        <p>${route.origin} → ${route.destination}</p>
        <button class="button secondary save-button" aria-pressed="${saved.has(route.id)}" data-action="save">
          ${icon('bookmark')} Guardar ruta
        </button>
        <button class="button secondary" data-action="print-report">Imprimir informe</button>
      </section>
      <section class="panel sectional-panel"><h2>Perfil de elevación</h2><div class="profile-body">${elevation(route)}</div></section>
    </div>
    <section class="panel sectional-panel report-weather" aria-labelledby="weather-title">
      <h2 id="weather-title" tabindex="-1">Pronóstico del recorrido</h2>${sourceField('mode')}
      <div id="weather-status" role="status" class="weather-status"></div><div id="weather-result"></div>
    </section>`
  if (historical) document.querySelector('input[name=mode][value=historico]').checked = true
  loadWeather({ date: params.get('dia'), pace: params.get('ritmo'), hour: params.get('salida') })
}

const sections = [
  ['meteo', 'Explorador meteo', 'Temperatura, humedad y viento en cada punto de la ruta.', 'cloud'],
  ['comparar', 'GFS vs. IA', 'Compara las dos resoluciones al mismo lugar y hora.', 'layers'],
  ['expediciones', 'Expediciones', 'Vuelve a los trazados que guardaste en este dispositivo.', 'bookmark'],
  ['modelo', 'Acerca del modelo', 'Consulta qué datos usa BurrosMX y cómo calcula el pronóstico.', 'info'],
]

function more() {
  main.innerHTML = `${heading('Más secciones', 'Explora el pronóstico, el modelo y tus rutas guardadas.', 'Senda')}
    <div class="section-links">${sections.map(([id, name, copy, symbol]) => `
    <a href="#${id}" class="panel"><span class="section-link-icon">${icon(symbol)}</span>
    <div><h2>${name}</h2><p>${copy}</p></div>${icon('arrow')}</a>`).join('')}
    <a href="tracking/prueba.html" class="panel"><span class="section-link-icon">${icon('route')}</span>
    <div><h2>Seguimiento GPS</h2><p>Prueba el registro de un recorrido y su exportación.</p></div>${icon('arrow')}</a></div>`
}

function model() {
  main.innerHTML = `${heading('Acerca del modelo', 'El ensamble BurrosMX estima condiciones de montaña para planificar recorridos en Áncash.', 'BurrosMX · Hackathon IA PUCP')}
    <section class="panel sectional-panel model-section">
      <h2>Del pronóstico al sendero</h2>
      <ol><li>NOAA GFS vía Open-Meteo alimenta la grilla de entrada de aproximadamente 27 km.</li>
      <li>Siete redes de cinco familias refinan temperatura, humedad y los dos componentes del viento a una grilla de 3 km.</li>
      <li>La app toma la celda más cercana a cada muestra del trazado y estima la hora de paso para ida y vuelta.</li></ol>
      <h2>Qué mide la comparación</h2>
      <p>Ventanas ordena los recorridos por exposición al frío y viento sostenido. Una celda de 3 km puede cubrir varios puntos del camino. Consulta pronósticos de precipitación y avisos locales para evaluar las condiciones de salida.</p>
      <a class="button secondary" href="#comparar">Comparar GFS e IA ${icon('arrow')}</a>
    </section>`
}

function windows() {
  main.innerHTML = `${heading('Ventanas de salida', 'Compara qué caminata tiene la menor exposición estimada hoy y cuál enfrenta condiciones menos favorables.', 'Pronóstico de montaña')}
    <section id="ranking-global" class="panel sectional-panel">
      ${sourceField('ventanas-fuente')}<p role="status" class="weather-status"></p><div data-ranking></div>
    </section>`
  request = new AbortController()
  mountRanking(main.querySelector('#ranking-global'), destinations(), request.signal)
}

function explorer(route, compare) {
  main.innerHTML = `${heading(compare ? 'GFS vs. IA' : 'Explorador meteo',
      compare ? 'Consulta las diferencias entre GFS y BurrosMX a la misma hora y punto.' :
        'Revisa condiciones estimadas en puntos reales del sendero y selecciona la hora de paso.',
      'Pronóstico de montaña')}
    <div class="explorer-layout">
      <section class="panel map-panel" aria-label="Mapa meteorológico">
        <div class="panel-header"><h2>${route.name}</h2></div>
        <div class="${compare ? 'reveal-map' : ''}">
          <div id="mapa" role="region" aria-label="Mapa interactivo de condiciones estimadas"></div>
          ${compare ? '<div id="mapa-ia" aria-hidden="true"></div><div class="reveal-divider" aria-hidden="true"></div><span class="reveal-gfs">GFS · 27 km</span><span class="reveal-ia">IA · 3 km</span>' : ''}
        </div>
        ${compare ? `<div class="reveal-control"><label for="model-reveal">Desliza para comparar GFS e IA</label><input id="model-reveal" type="range" min="12" max="88" value="50"></div>` : ''}
        <p class="map-legend">${compare ? 'Misma escala de color para ambas estimaciones.' : 'Toca un punto para consultar sus condiciones.'}</p></section>
      <section id="explorer" class="panel sectional-panel" aria-label="Pronóstico del sendero">
        <div class="field"><label for="explorer-destino">Destino</label><select id="explorer-destino">${optionsFor(destinations(), route.areaId)}</select></div>
        ${sourceField('explorer-fuente')}<p role="status" class="weather-status"></p><div data-explorer></div>
      </section>
    </div>`
  map = drawMap(route)
  const layers = [{ overlay: L.layerGroup().addTo(map), key: compare ? 'coarse' : 'value' }]
  if (compare) {
    comparisonMap = drawMap(route, 'mapa-ia', false)
    layers.push({ overlay: L.layerGroup().addTo(comparisonMap), key: 'value' })
    const sync = () => comparisonMap?.setView(map.getCenter(), map.getZoom(), { animate: false })
    map.on('moveend zoomend', sync)
    sync()
    const slider = main.querySelector('#model-reveal')
    slider.addEventListener('input', () => main.querySelector('.reveal-map').style.setProperty('--reveal', `${slider.value}%`))
  }
  const updateMap = (points, active, select) => {
    const values = compare ? points.flatMap(point => [point.value, point.coarse]) : points.map(point => point.value)
    const low = Math.min(...values), range = Math.max(...values) - low || 1
    for (const { overlay, key } of layers) {
      overlay.clearLayers()
      points.forEach((sample, index) => {
        const colors = ['#175646', '#655713', '#8e4318']
        const value = sample[key]
        const color = colors[Math.min(2, Math.floor(3 * (value - low) / range))]
        L.circleMarker([sample.lat, sample.lon], { radius: index === active ? 9 : 5, weight: 2,
          color: '#fff', fillColor: color, fillOpacity: 1 }).bindTooltip(`${number.format(value)} ${sample.unit}`)
          .on('click', () => select(index)).addTo(overlay)
      })
    }
  }
  request = new AbortController()
  mountExplorer(main.querySelector('#explorer'), route, request.signal, updateMap, compare)
}

function navigate(focus) {
  if (!sarHashGuard.allow(location.hash, disposeSarMap?.hasUnsavedChanges?.(),
    () => window.confirm('Hay cambios cartográficos sin guardar. ¿Salir y descartarlos?'),
    hash => history.replaceState(history.state, '', location.pathname + location.search + hash))) return
  disposeSarMap?.()
  disposeSarMap = undefined
  request?.abort()
  rankingRequest?.abort()
  terrain?.dispose()
  comparisonMap?.remove()
  comparisonMap = undefined
  map?.remove()
  map = mark = terrain = undefined
  const [fragment, query] = location.hash.slice(1).split('?')
  const [page = 'perfiles', id] = fragment.split('/').filter(Boolean)
  const bottomNav = document.querySelector('.bottom-nav')
  bottomNav.hidden = page === 'perfiles' || isSarPage(page)
  document.querySelector('.ag-sar-nav').hidden = !isSarPage(page)
  selected = routes.get(id) || routes.get(lastRoute)
  if (page === 'ruta' || page === 'planificador') lastRoute = selected.id
  const area = routes.get(selected.areaId)
  const navPage = ['sar-ventanas','sar-equipos','sar-informes'].includes(page) ? 'sar-mas' : page === 'sar-sos' ? 'sar' : page === 'ruta' ? 'rutas' : page === 'guardadas' ? 'expediciones' :
    ['combinar', 'informe'].includes(page) ? 'planificador' : page
  const subpages = sections.map(([key]) => key)
  document.querySelectorAll('[data-nav]').forEach(link => {
    if (link.dataset.nav === navPage) link.setAttribute('aria-current', 'page')
    else if (link.dataset.nav === 'mas' && subpages.includes(navPage)) link.setAttribute('aria-current', 'location')
    else link.removeAttribute('aria-current')
  })
  switch (page) {
    case 'perfiles':
      renderProfiles(main)
      break
    case 'sar':
      renderSarHome(main)
      break
    case 'sar-sos':
      disposeSarMap = renderSarSos(main)
      break
    case 'sar-misiones':
      renderSarMissions(main)
      break
    case 'sar-mas':
      renderSarMore(main)
      break
    case 'sar-ventanas':
      disposeSarMap = mountOperationalWindows(main)
      break
    case 'sar-equipos':
      mountEquipment(main)
      break
    case 'sar-informes':
      mountSarReport(main, id)
      break
    case 'sar-mapa':
      disposeSarMap = mountSearchMap(main, id)
      break
    case 'sar-meteo':
      disposeSarMap = mountSearchMap(main, id, {weatherOnly: true})
      break
    case 'ruta':
    case 'planificador':
      detail(selected, page === 'planificador', page === 'planificador' && !id)
      break
    case 'combinar':
      compose(selected.id)
      break
    case 'informe':
      expedition(selected, new URLSearchParams(query))
      break
    case 'rutas':
      catalog(false)
      break
    case 'guardadas':
    case 'expediciones':
      catalog(true)
      break
    case 'ventanas':
      windows()
      break
    case 'meteo':
    case 'comparar':
      explorer(area, page === 'comparar')
      break
    case 'modelo':
      model()
      break
    case 'mas':
      more()
      break
    default:
      home()
  }
  const title = document.querySelector('#page-title')
  document.title = page === 'perfiles'
    ? 'AndesGuard AI · BurrosMX'
    : `${title?.textContent || 'Inicio'} · AndesGuard AI`
  sarHashGuard.accept(location.hash)
  if (focus) {
    window.scrollTo(0, 0)
    title.focus({ preventScroll: true })
  }
}

main.addEventListener('click', event => {
  const button = event.target.closest('[data-action]')
  if (!button) return
  switch (button.dataset.action) {
    case 'map-3d':
    case 'map-2d':
      switchMap(button.dataset.action.slice(-2))
      break
    case 'zoom-in':
    case 'zoom-out':
      terrain?.zoom(button.dataset.action === 'zoom-in' ? 1.25 : .8)
      break
    case 'rotate-map':
      terrain?.rotate()
      break
    case 'center':
      centerMap()
      break
    case 'view-region':
      terrain?.showRegion()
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
    case 'rank-destination': {
      const group = main.querySelector('#rank-destination')
      button.hidden = true
      group.hidden = false
      group.querySelector('input:checked').focus()
      // Comparar variantes puede convivir con el pronóstico de un trazado.
      rankingRequest = new AbortController()
      mountRanking(group, variantsOf(selected), rankingRequest.signal, true)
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
    case 'print-report':
      window.print()
      break
    case 'gpx':
      downloadGpx(selected.id, `${selected.name} (ida y vuelta)`, [roundTrip(selected.track)])
      break
  }
})

main.addEventListener('input', event => {
  if (event.target.id === 'profile-position') profilePoint(event.target)
})

main.addEventListener('change', event => {
  const { id, name, value } = event.target
  if (id === 'plan-destino') location.hash = `planificador/${value}`
  if (id === 'variant') location.hash = `${location.hash.startsWith('#planificador') ? 'planificador' : 'ruta'}/${value}`
  if (id === 'explorer-destino') location.hash = `${location.hash.startsWith('#comparar') ? 'comparar' : 'meteo'}/${value}`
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
  window.addEventListener('beforeunload', event => {
    if (disposeSarMap?.hasUnsavedChanges?.()) {
      event.preventDefault()
      event.returnValue = ''
    }
  })
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(console.warn)
} catch {
  main.innerHTML = '<p role="alert" class="catalog-status">No se pudieron cargar las rutas. <button class="button secondary" id="reload">Recargar</button></p>'
  document.querySelector('#reload').addEventListener('click', () => location.reload())
}
