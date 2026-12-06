import { compareDepartures } from './plan.mjs'
import { fetchForecast, heading, mountExplorer, mountModelEvidence, mountRanking, mountTodayPick, optionsFor, showChain, sourceField } from './secciones.mjs'
import { downloadGpx, roundTrip } from './trazado.mjs'
import { composerMarkup, mountComposer } from './combinar.mjs'
import { renderProfiles } from './perfiles.mjs'
import { renderSarHome, renderSarMissions, renderSarMore, renderSarSos } from './sar/index.mjs'
import { isSarPage, createHashGuard } from './sar/navigation.mjs'
import { mountSearchMap } from './sar/search-map.mjs'
import { mountOperationalWindows } from './sar/operational-windows-ui.mjs'
import { mountEquipment } from './sar/equipment-ui.mjs'
import { mountSarReport } from './sar/report-ui.mjs'
import { createMissionStore } from './sar/mission-store.mjs'
import { accessBanner, accessChip, accessLine, closedSection, dur, mountAccess, walkTimes } from './acceso.mjs'
let disposeSarMap
let access = { rutas: {} }
let roads = { rutas: {} }  // caminos.json: trazado por carretera de cada tramo de ida
let accessRequest
let titleWatch
const accessOf = route => access.rutas[route.areaId]
const isClosed = route => accessOf(route)?.estado === 'cerrada'
const verifiedLabel = () => access.verificado
  ? new Intl.DateTimeFormat('es-PE', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }).format(new Date(access.verificado)) : ''
// En celular, la cabecera con la cordillera solo se ve en Inicio y en perfiles; las pantallas internas usan su propia barra.
const COMPACT = ['ruta', 'planificador', 'combinar', 'informe', 'rutas', 'guardadas', 'expediciones', 'ventanas', 'meteo', 'comparar', 'modelo', 'mas']
const sarHashGuard = createHashGuard(location.hash)

const main = document.querySelector('main')
const announcement = document.querySelector('#anuncio')
// Aviso breve visible para pantallas táctiles, donde no hay etiqueta al pasar el mouse. Los lectores de pantalla ya oyen #anuncio.
const toast = Object.assign(document.createElement('p'), { className: 'toast' })
toast.setAttribute('aria-hidden', 'true')
document.body.append(toast)
let toastTimer
function showToast(text) {
  if (!matchMedia('(hover: none)').matches) return
  toast.textContent = text
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => { toast.textContent = '' }, 2_500)
}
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

// Distancia de ida y subida a ritmo normal (DIN 33466); el ritmo elegido en «Cómo llegar» actualiza [data-walk-up].
function metrics(route, live) {
  const walk = walkTimes(route)
  return `<dl class="metrics">
    <div><dt>${icon('route')} Distancia de ida</dt><dd>${walk.km < 1 ? `${Math.round(walk.km * 100) * 10} m` : km(walk.km)}</dd></div>
    <div><dt>${icon('up')} Desnivel</dt><dd>+${height(route.ascent)}</dd></div>
    <div><dt>${icon('clock')} Subida</dt><dd${live ? ' data-walk-up' : ''}>${dur(walk.up)}</dd><dd class="metric-note"${live ? ' data-pace-name' : ''}>ritmo normal</dd></div>
  </dl>`
}

function routeCard(route, index) {
  return `<article class="route-card${isClosed(route) ? ' is-closed' : ''}">
    <div class="card-photo">
      <img src="fotos/${route.areaId}.webp" alt="" loading="${index < 3 ? 'eager' : 'lazy'}" decoding="async">
      <span class="card-chips"><span class="difficulty">${route.difficulty}</span>${accessChip(accessOf(route))}</span>
    </div>
    <div class="card-body">
      <p class="place">${icon('pin')} ${route.area}</p>
      <h3>${route.name}${route.id !== route.areaId ? ` <small>· ${route.wayName}</small>` : ''}</h3>
      ${metrics(route)}
      ${accessLine(accessOf(route))}
      <a class="card-link" href="#ruta/${route.id}" aria-label="${isClosed(route) ? 'Ver estado' : 'Ver ruta'}: ${route.name}">${isClosed(route) ? 'Ver estado' : 'Ver ruta'} ${icon('arrow')}</a>
    </div>
  </article>`
}

const destinations = () => [...routes.values()].filter(route => route.areaId === route.id)
// Las recomendaciones (Inicio, Ventanas) no proponen rutas cerradas.
const openDestinations = () => destinations().filter(route => !isClosed(route))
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
  main.innerHTML = `${heading('Rutas de Áncash')}
    <section class="catalog catalog-only" aria-label="Destinos">
      <p class="route-count">${list.length} destinos · distancia de ida y subida a ritmo normal</p>
      <div class="cards">${list.map(routeCard).join('')}</div>
    </section>`
}

function home() {
  main.innerHTML = `<section id="today-pick" class="today-pick" aria-label="La mejor salida según el modelo"></section>
  <section class="hero" aria-labelledby="page-title">
    <div class="hero-copy">
      <h1 id="page-title" tabindex="-1">Explora a tu ritmo.</h1>
      <p class="hero-description">Elige un sendero y la mejor hora para salir.</p>
      <div class="hero-actions">
        <a class="button primary" href="#ventanas">Comparar hoy ${icon('arrow')}</a>
        <a class="button secondary" href="#rutas">Explorar rutas</a>
      </div>
    </div>
    <figure class="hero-photo">
      <img src="fotos/churup.webp" alt="La Laguna Churup y las montañas que la rodean" fetchpriority="high">
      <figcaption>${icon('pin')} Laguna Churup · Cordillera Blanca</figcaption>
    </figure>
  </section>
  <section class="catalog" aria-labelledby="catalog-title">
    <div class="section-heading"><h2 id="catalog-title">Rutas de Áncash</h2>
      <a class="button secondary" href="#rutas">Ver las ${destinations().length} rutas ${icon('arrow')}</a>
    </div>
    <div class="cards">${openDestinations().slice(0, 3).map(routeCard).join('')}</div>
  </section>`
  request = new AbortController()
  mountTodayPick(main.querySelector('#today-pick'), openDestinations(), request.signal)
}

function detail(route, planning, regional) {
  const variants = variantsOf(route)
  const info = accessOf(route)
  const closed = isClosed(route)
  const start = route.profile[0][2], end = route.profile.at(-1)[2]
  // Comparar variantes con el modelo: en la ficha y en el planificador usan el mismo bloque.
  const compareVariants = variants.length > 1 ? `<p>Los dos trazados parten de ${info?.inicio ?? route.origin} y llegan al mismo punto. El modelo compara el frío y el viento en las celdas de 3 km por donde pasa cada uno.</p>
    <button class="button secondary" data-action="rank-destination">Comparar con el modelo ${icon('arrow')}</button>
    <div id="rank-destination" hidden>${sourceField('destino-fuente')}<p role="status" class="weather-status"></p><div data-ranking></div></div>` : ''
  main.innerHTML = `<div class="route-view">
    ${planning ? `<p class="eyebrow planning-label">Planificador de rutas</p><div class="planning-tools"><div class="field route-picker">
      <label for="plan-destino">Destino</label><select id="plan-destino">${optionsFor(destinations(), route.areaId)}</select></div>
      <a class="button secondary" href="#combinar/${route.id}">${icon('route')} Combinar rutas</a></div>` : `<div class="app-bar">
        <a class="icon-button" href="#rutas" aria-label="Volver a todas las rutas">${icon('back')}</a>
        <span class="app-bar-title" aria-hidden="true">${route.name}</span>
        <button class="icon-button save-button" aria-pressed="${saved.has(route.id)}" data-action="save" aria-label="Guardar ruta">${icon('bookmark')}</button>
      </div><a class="back-link" href="#rutas">${icon('back')} Todas las rutas</a>`}
    <header class="route-heading">
      <div><p class="eyebrow">${icon('pin')} ${route.area}</p>
        <div class="route-title"><h1 id="page-title" tabindex="-1">${route.name}</h1>
          <button class="icon-button save-button" aria-pressed="${saved.has(route.id)}" data-action="save" aria-label="Guardar ruta">
            ${icon('bookmark')}
          </button></div></div>
    </header>
    ${accessBanner(info)}
    <div class="route-layout">
      <section class="map-panel panel" aria-labelledby="map-title" data-regional="${regional}">
        <div class="panel-header">
          <div><h2 id="map-title">Mapa del sendero</h2></div>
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
        <div class="map-footer"><div class="map-legend"><span><b class="way-key">A</b> Inicio</span><span><b class="way-key">B</b> Destino (punto de vuelta)</span>
          <span><i></i> Trazado seleccionado</span>${variants.length > 1 ? '<span><i class="alt-line"></i> Otra variante</span>' : ''}</div>
          <button class="button secondary" data-action="view-region" ${mapMode === '2d' ? 'hidden' : ''}>Ver toda la zona</button></div>
      </section>
      <section class="route-summary panel" aria-labelledby="summary-title">
        <div class="summary-top"><h2 id="summary-title">En esta ruta</h2><span class="difficulty">${route.difficulty}</span></div>
        <p>${route.description}</p>
        ${variants.length > 1 ? `<div class="field"><label for="variant">Trazado</label>
          <select id="variant">${variants.map(item => `<option value="${item.id}"${route.id === item.id ? ' selected' : ''}>${item.wayName}</option>`).join('')}</select>
          </div><p class="variant-note">${route.wayNote}</p>` : ''}
        ${metrics(route, true)}
        <p class="metric-note">Regresas por el mismo sendero.</p>
        <dl class="trailheads">
          <div><dt><b class="way-key">A</b> Inicio</dt><dd>${info?.inicio ?? route.origin}<small>${info ? `${info.inicioDetalle} · ` : ''}${height(start)}</small></dd></div>
          <div><dt><b class="way-key">B</b> Destino</dt><dd>${route.destination}<small>Punto de vuelta · ${height(end)}</small></dd></div>
        </dl>
        <button class="button primary plan-cta" data-action="planner" aria-controls="pronostico" aria-expanded="false"${closed ? ' disabled' : ''}>
          ${icon('cloud')} Planear con el clima ${icon('arrow')}
        </button>
        ${closed ? `<button class="button secondary track-cta" disabled>${icon('target')} Seguir con GPS y SOS</button>
          <p class="metric-note closed-note">Desactivados mientras la ruta esté cerrada.</p>`
          : `<a class="button secondary track-cta" href="tracking/prueba.html#${route.id}">${icon('target')} Seguir con GPS y SOS</a>`}
        ${info ? '' : `<a class="official" href="${route.official}" target="_blank" rel="noopener">Consultar acceso al sendero ${icon('up')}</a>`}
      </section>
    </div>
    ${!planning && compareVariants && !closed ? `<section id="destino-opciones" class="panel sectional-panel" aria-labelledby="destino-title">
      <h2 id="destino-title">¿Qué trazado conviene hoy?</h2>${compareVariants}</section>` : ''}
    ${!info ? '' : closed ? closedSection(info, verifiedLabel()) : '<section class="panel access" data-access aria-labelledby="access-title"></section>'}
    ${planning ? `<section id="destino-opciones" class="panel sectional-panel" aria-labelledby="destino-title">
      <h2 id="destino-title">Alternativas hacia el mismo destino</h2>
      ${compareVariants ||
        '<p>Hay un solo trazado verificado hasta este destino. Puedes comparar los demás destinos en Ventanas.</p><a class="button secondary" href="#ventanas">Comparar destinos</a>'}
    </section>` : `<a class="button secondary planner-link" href="#planificador/${route.id}">${icon('route')} Combinar con otras rutas</a>`}
    <details class="profile-section panel">
      <summary><span>${icon('up')} Perfil de elevación</span><span class="summary-end">${height(route.highest)} máx. ${icon('down')}</span></summary>
      <div class="profile-body">${elevation(route)}</div>
    </details>
    <section id="pronostico" class="planner panel" hidden aria-labelledby="weather-title">
      <div class="panel-header">
        <div><h2 id="weather-title" tabindex="-1">Planea tu salida</h2></div>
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
  const accessRoot = main.querySelector('[data-access]')
  if (accessRoot) {
    accessRequest = new AbortController()
    mountAccess(accessRoot, route, info, verifiedLabel(), accessRequest.signal, roads.rutas[route.areaId] ?? [])
  }
  // Barra de la ficha en celular: al salir el título de la pantalla, se fija con el nombre en chico.
  const bar = main.querySelector('.app-bar')
  if (bar) {
    titleWatch = new IntersectionObserver(([entry]) => {
      bar.classList.toggle('is-stuck', !entry.isIntersecting && entry.boundingClientRect.top < 0)
    }, { rootMargin: '-64px 0px 0px 0px' })
    titleWatch.observe(main.querySelector('#page-title'))
  }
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
    ${heading('Combinar rutas', 'Varias caminatas en un plan o puntos del mismo sendero.')}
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
  status.parentElement.querySelector('.data-chain')?.remove()
  status.textContent = 'Consultando el modelo BurrosMX… La primera consulta puede tardar unos segundos.'
  try {
    const data = await fetchForecast(selected.id, mode, active.signal)
    if (active.signal.aborted) return
    forecast = data
    status.textContent = mode === 'historico'
      ? 'Ejemplo histórico del 15 al 17 de julio de 2024. Estas condiciones corresponden a esas fechas.'
      : data.meta.aviso || `Pronóstico desde ${labelDay(data.meta.horas[0].slice(0, 10))}, ${data.meta.horas[0].slice(11, 16)} (Perú).`
    showChain(status, data.meta, active.signal)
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
  // La salida que elegiría solo el GFS de 27 km, para mostrar si el modelo cambia la hora.
  const gfsBest = compareDepartures(forecast, minutes, schedule.date, undefined, 'gfs')
    .reduce((winner, option) => !winner || option.exposure < winner.exposure ? option : winner, null)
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
    ${current ? report(current, best, minutes, gfsBest) : '<p>No hay salidas de ida y vuelta en el horario de comparación para este día y ritmo.</p>'}
    <p class="small-note">Se comparan salidas desde las 06:00 con regreso hasta las 17:00. El índice pondera el frío y el viento previstos en el recorrido. Consulta lluvia, rayos, ráfagas y el estado del sendero antes de salir.</p>
    <details class="model-notes"><summary>Datos y límites del modelo</summary>
      <p>${forecast.meta.modo === 'historico' ? 'GFS oficial de la competencia.' : '<a href="https://open-meteo.com/en/docs/gfs-api">NOAA GFS vía Open-Meteo</a> con su configuración por defecto, muestreado en la grilla de entrada de 0,25°.'}
      El modelo BurrosMX usa ${forecast.meta.modelos} redes de ${forecast.meta.familias} familias para refinar el GFS a una grilla de 3 km.
      El terreno proviene de un modelo de elevación independiente. Cada punto del sendero usa su celda meteorológica más cercana.</p>
    </details>`
}

function report(current, best, minutes, gfsBest) {
  const compareRows = current.steps.filter((step, i, arr) => i % Math.max(1, Math.ceil(arr.length / 6)) === 0 || i === arr.length - 1)
  const notes = current === best ? 'Menor exposición estimada a frío y viento de las salidas disponibles.' : `Menor exposición estimada a las ${best.hour.slice(11, 16)}.`
  const full = location.hash.startsWith('#informe/')
  const params = new URLSearchParams({ modo: forecast.meta.modo, dia: schedule.date, ritmo: schedule.pace, salida: current.hour })
  // Lo mismo según el GFS de 27 km, para que se vea qué aporta el modelo en esta salida.
  const gfsCold = Math.min(...current.steps.map(step => step.gfs.temp))
  const gfsWind = Math.max(...current.steps.map(step => step.gfs.wind))
  const gfsHour = gfsBest && best && gfsBest.hour !== best.hour
    ? `<p class="gfs-hour">Con solo GFS saldrías a las ${gfsBest.hour.slice(11, 16)}.</p>` : ''
  return `<div class="forecast-card">
      <div><span class="model-seal">Modelo BurrosMX · 3 km</span>
        <h3>${current.hour.slice(11, 16)}–${times.format(current.end)} <span>· ${duration(minutes)} ida y vuelta</span></h3><p>${notes}</p>${gfsHour}</div>
      <dl class="weather-metrics">
        <div><dt>Temperatura mínima</dt><dd>${number.format(current.cold)} °C</dd><dd class="gfs-says">GFS: ${number.format(gfsCold)} °C</dd></div>
        <div><dt>Viento máximo</dt><dd>${number.format(current.wind)} km/h</dd><dd class="gfs-says">GFS: ${number.format(gfsWind)} km/h</dd></div>
      </dl>
    </div>
    ${full ? '' : `<a class="button secondary expedition-link" href="#informe/${selected.id}?${params}">Abrir informe de la expedición ${icon('arrow')}</a>`}
    <details id="comparison" class="comparison" ${full ? 'open' : ''}><summary>Comparar modelo y GFS por tramo</summary>
      <p>Cada fila muestra condiciones estimadas a la hora de paso. Dentro de una misma celda de 3 km, la variación se debe a la hora.</p>
      <div class="compare-scroll" role="region" aria-label="Comparación meteorológica por tramo" tabindex="0">
        <table><caption>Valores a la hora de Perú. Modelo ≈ 3 km · GFS ≈ 27 km.</caption>
          <thead><tr><th scope="col">Punto y hora</th><th scope="col">Modelo</th><th scope="col">GFS</th></tr></thead>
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
  ['modelo', 'Nuestro modelo y los datos', 'Del GFS de 27 km a 3 km con los datos del hackathon', 'info'],
  ['meteo', 'Explorador meteo', 'Clima en cada punto de la ruta', 'cloud'],
  ['comparar', 'GFS vs. modelo', '27 km frente a 3 km', 'layers'],
  ['expediciones', 'Expediciones', 'Tus rutas guardadas', 'bookmark'],
]

function more() {
  main.innerHTML = `${heading('Más secciones')}
    <div class="section-links">
    <a href="tracking/prueba.html" class="panel"><span class="section-link-icon">${icon('target')}</span>
    <div><h2>Seguimiento GPS</h2><p>Avisos de desvío y SOS</p></div>${icon('arrow')}</a>${sections.map(([id, name, copy, symbol]) => `
    <a href="#${id}" class="panel"><span class="section-link-icon">${icon(symbol)}</span>
    <div><h2>${name}</h2><p>${copy}</p></div>${icon('arrow')}</a>`).join('')}</div>`
}

function model() {
  main.innerHTML = `${heading('Nuestro modelo y los datos', 'Del GFS de 27 km a una grilla de 3 km sobre la Cordillera Blanca.', 'BurrosMX · Hackathon IA PUCP 2026')}
    <section class="panel sectional-panel model-section">
      <h2>Lo que aprendió</h2>
      <div id="model-evidence"></div>
    </section>
    <section class="panel sectional-panel model-section">
      <h2>Los datos del hackathon</h2>
      <dl class="data-facts">
        <div><dt>Horas de entrenamiento</dt><dd>2935</dd><dd class="fact-note">Del 18 de febrero al 30 de junio de 2024</dd></div>
        <div><dt>Entrada · GFS</dt><dd>17 × 13</dd><dd class="fact-note">Celdas de unos 27 km</dd></div>
        <div><dt>Objetivo · WRF</dt><dd>70 × 35</dd><dd class="fact-note">Simulaciones a 3 km</dd></div>
        <div><dt>Variables</dt><dd>4</dd><dd class="fact-note">Temperatura, humedad y viento U y V</dd></div>
      </dl>
      <p>Cada hora tiene el GFS de entrada y la simulación WRF de 3 km que el modelo debe reproducir. El relieve de la grilla fina, también del reto, le dice dónde hay valles y cumbres.</p>
    </section>
    <section class="panel sectional-panel model-section">
      <h2>Cómo llega al sendero</h2>
      <ol><li>Descargamos el GFS de NOAA cada 2 horas vía Open-Meteo, la misma fuente del reto.</li>
      <li>Siete redes de cinco familias lo refinan a la grilla de 3 km; la app usa su promedio.</li>
      <li>Cada punto del sendero toma su celda de 3 km a la hora en que pasarías por ahí.</li></ol>
      <details class="small-note rank-method"><summary>Qué tan confiable es</summary>
        <p>Esta versión compacta de 7 redes aún no tiene una validación propia frente a WRF. Por eso la app muestra siempre el GFS al lado. Lluvia, rayos y ráfagas quedan fuera del modelo.</p></details>
      <div class="hero-actions">
        <a class="button primary" href="#ventanas">Ver qué cambia hoy ${icon('arrow')}</a>
        <a class="button secondary" href="#comparar">Comparar en el mapa</a>
      </div>
    </section>`
  request = new AbortController()
  mountModelEvidence(main.querySelector('#model-evidence'), routes.get('laguna69'), request.signal)
}

function windows() {
  main.innerHTML = `${heading('Ventanas de salida', 'La caminata con menos frío y viento.')}
    <section id="ranking-global" class="panel sectional-panel">
      ${sourceField('ventanas-fuente')}<p role="status" class="weather-status"></p><div data-ranking></div>
    </section>`
  request = new AbortController()
  mountRanking(main.querySelector('#ranking-global'), openDestinations(), request.signal)
}

function explorer(route, compare) {
  main.innerHTML = `${heading(compare ? 'GFS vs. modelo' : 'Explorador meteo',
      compare ? 'El mismo punto y hora a 27 km y a 3 km.' : 'Toca un punto del sendero.')}
    <div class="explorer-layout">
      <section class="panel map-panel" aria-label="Mapa meteorológico">
        <div class="panel-header"><h2>${route.name}</h2></div>
        <div class="${compare ? 'reveal-map' : ''}">
          <div id="mapa" role="region" aria-label="Mapa interactivo de condiciones estimadas"></div>
          ${compare ? '<div id="mapa-ia" aria-hidden="true"></div><div class="reveal-divider" aria-hidden="true"></div><span class="reveal-gfs">GFS · 27 km</span><span class="reveal-ia">Modelo · 3 km</span>' : ''}
        </div>
        ${compare ? `<div class="reveal-control"><label for="model-reveal">Desliza para comparar GFS y modelo</label><input id="model-reveal" type="range" min="12" max="88" value="50"></div>` : ''}
        <p class="scale-legend" id="map-scale"></p></section>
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
    const colors = ['#175646', '#655713', '#8e4318']
    const cut = k => number.format(low + range * k / 3)
    main.querySelector('#map-scale').innerHTML = colors.map((color, k) => `<span><i style="background:${color}"></i>${cut(k)}–${cut(k + 1)}</span>`).join('') +
      ` ${points[0].unit}${compare ? ' · misma escala en ambos mapas' : ''}`
    for (const { overlay, key } of layers) {
      overlay.clearLayers()
      points.forEach((sample, index) => {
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

// AndesSAR sin misiones: un solo paso claro en lugar de controles desactivados (la clase oculta el resto en tema.css).
function emptySar(page) {
  let count = 0
  try { count = createMissionStore().list().length } catch { return }
  if (count) return
  const box = document.createElement('div')
  box.className = 'panel ag-empty-mission'
  box.innerHTML = `<p>${page === 'sar-meteo' ? 'Puedes ver las capas del modelo y de GFS en el mapa. Para analizar sectores, primero crea una misión.' : 'Primero crea una misión ficticia.'}</p>
    <a class="button primary" href="#sar-misiones">Crear misión</a>`
  main.querySelector('#page-title').after(box)
  main.firstElementChild.classList.add('ag-sin-mision')
}

function navigate(focus) {
  if (!sarHashGuard.allow(location.hash, disposeSarMap?.hasUnsavedChanges?.(),
    () => window.confirm('Hay cambios cartográficos sin guardar. ¿Salir y descartarlos?'),
    hash => history.replaceState(history.state, '', location.pathname + location.search + hash))) return
  disposeSarMap?.()
  disposeSarMap = undefined
  request?.abort()
  rankingRequest?.abort()
  accessRequest?.abort()
  titleWatch?.disconnect()
  terrain?.dispose()
  comparisonMap?.remove()
  comparisonMap = undefined
  map?.remove()
  map = mark = terrain = undefined
  const [fragment, query] = location.hash.slice(1).split('?')
  const [page = 'perfiles', id] = fragment.split('/').filter(Boolean)
  const bottomNav = document.querySelector('.bottom-nav')
  bottomNav.hidden = page === 'perfiles' || isSarPage(page)
  document.body.classList.toggle('compact-header', COMPACT.includes(page))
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
  if (['sar-mapa', 'sar-meteo', 'sar-ventanas', 'sar-informes'].includes(page)) emptySar(page)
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
      main.querySelectorAll('[data-action=save]').forEach(item => item.setAttribute('aria-pressed', active))
      try {
        localStorage.setItem('senda:rutas', JSON.stringify([...saved]))
        announcement.textContent = active ? 'Ruta guardada.' : 'Ruta eliminada de guardadas.'
        showToast(active ? 'Ruta guardada' : 'Ruta quitada de guardadas')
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
      mountRanking(group, variantsOf(selected), rankingRequest.signal, true, accessOf(selected)?.variantes ?? '')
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
  const [response, accessResponse, roadsResponse] = await Promise.all(
    ['rutas.json', 'acceso.json', 'caminos.json'].map((file, index) => index ? fetch(file).catch(() => null) : fetch(file)))
  if (!response.ok) throw new Error('No se cargaron las rutas.')
  for (const route of await response.json()) routes.set(route.id, route)
  // Sin acceso.json o caminos.json la app sigue funcionando: sin «Cómo llegar» o sin su mapa.
  if (accessResponse?.ok) access = await accessResponse.json()
  if (roadsResponse?.ok) roads = await roadsResponse.json()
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
