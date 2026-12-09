import { compareDepartures } from './plan.mjs'
import { fetchForecast, heading, mountExplorer, mountModelEvidence, mountRanking, mountTodayPick, optionsFor, showChain, sourceField } from './secciones.mjs'
import { downloadGpx, roundTrip } from './trazado.mjs'
import { composerMarkup, mountComposer, palette } from './combinar.mjs'
import { renderProfiles } from './perfiles.mjs'
import { mountComparator } from './comparador.mjs'
import { mountWeather } from './clima.mjs'
import { coverMap } from './mapa-base.mjs'
import { apiBase, apiUrl, setApiBase } from './api.mjs'
import { renderSarHome, renderSarMissions, renderSarMore, renderSarSos, rescueCounts } from './sar/index.mjs'
import { isSarPage, createHashGuard } from './sar/navigation.mjs'
import { mountSearchMap } from './sar/search-map.mjs'
import { mountOperationalWindows } from './sar/operational-windows-ui.mjs'
import { mountEquipment } from './sar/equipment-ui.mjs'
import { mountSarReport } from './sar/report-ui.mjs'
import { createMissionStore } from './sar/mission-store.mjs'
import { accessBanner, accessChip, accessLine, accessRoads, closedSection, dur, mountAccess, startWindow, walkTimes } from './acceso.mjs'
import { mountTracking, onTrackingChange, trackingActive } from './tracking/seguimiento.mjs'
import { mountCuenta, mountLogin } from './cuenta.mjs'
import { loadServices } from './services/cargar.mjs'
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
const COMPACT = ['ruta', 'planificador', 'combinar', 'informe', 'rutas', 'guardadas', 'expediciones', 'ventanas', 'clima', 'meteo', 'comparar', 'modelo', 'mas', 'seguimiento', 'cuenta']
// #cuenta es de las dos secciones: se ve con la barra de la última que se usó.
let section = 'senda'
// Iniciar sesión es obligatorio: sin sesión solo se ve la pantalla de entrada, y al entrar o salir se vuelve a dibujar.
// Sin servidor configurado (sin services/config.mjs) la app funciona sin cuentas, como antes.
// Con sesión, el rol decide la sección sin pasar por #perfiles: 'rescuer' → AndesSAR, 'hiker' → Senda. null = sin cuentas.
let signedIn = null, accountServices = null, role = null, userId = null
const sessionReady = loadServices().then(async loaded => {
  accountServices = Object.assign({}, ...Object.values(loaded))
  const readRole = async () => { role = (await loaded.auth.getProfile().catch(() => null))?.role ?? 'hiker' }
  const user = await loaded.auth.currentUser()
  signedIn = Boolean(user)
  userId = user?.id ?? null
  if (user) await readRole()
  // Al cambiar de cuenta (salir y entrar con otra) se vuelve a leer el rol y se lleva a su sección.
  loaded.auth.onAuthChange(async next => {
    if ((next?.id ?? null) === userId) return
    userId = next?.id ?? null
    signedIn = Boolean(next)
    role = null
    if (next) {
      await readRole()
      if (next.id !== userId) return
      // Desde la cuenta o el selector se va al inicio de su sección; un enlace de su sección (p. ej. #sar-sos) se respeta.
      if (['', 'perfiles', 'cuenta'].includes(location.hash.slice(1).split(/[/?]/)[0])) history.replaceState(history.state, '', '#perfiles')
    }
    navigate(true)
  })
}, () => { signedIn = true })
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
const shortDays = new Intl.DateTimeFormat(locale, { weekday: 'short', day: 'numeric', timeZone: 'America/Lima' })
const chipDay = day => shortDays.format(new Date(`${day}T12:00:00-05:00`))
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
let plan = []  // etapas del plan en Planear: las mismas de Combinar (senda:etapas)
let chosen  // destino elegido en Planear (undefined: ninguno todavía)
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
      <img src="fotos/paron.webp" alt="La Laguna Parón y las montañas que la rodean" fetchpriority="high">
      <figcaption>${icon('pin')} Laguna Parón · Cordillera Blanca</figcaption>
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

function detail(route) {
  const variants = variantsOf(route)
  const info = accessOf(route)
  const closed = isClosed(route)
  const start = route.profile[0][2], end = route.profile.at(-1)[2]
  // Comparar variantes con el modelo: en la ficha y en el planificador usan el mismo bloque.
  const compareVariants = variants.length > 1 ? `<p>Los dos trazados parten de ${info?.inicio ?? route.origin} y llegan al mismo punto. El modelo compara el frío y el viento en las celdas de 3 km por donde pasa cada uno.</p>
    <button class="button secondary" data-action="rank-destination">Comparar con el modelo ${icon('arrow')}</button>
    <div id="rank-destination" hidden>${sourceField('destino-fuente')}<p role="status" class="weather-status"></p><div data-ranking></div></div>` : ''
  main.innerHTML = `<div class="route-view">
    <div class="app-bar">
        <a class="icon-button" href="#rutas" aria-label="Volver a todas las rutas">${icon('back')}</a>
        <span class="app-bar-title" aria-hidden="true">${route.name}</span>
        <button class="icon-button save-button" aria-pressed="${saved.has(route.id)}" data-action="save" aria-label="Guardar ruta">${icon('bookmark')}</button>
      </div><a class="back-link" href="#rutas">${icon('back')} Todas las rutas</a>
    <header class="route-heading">
      <div><p class="eyebrow">${icon('pin')} ${route.area}</p>
        <div class="route-title"><h1 id="page-title" tabindex="-1">${route.name}</h1>
          <button class="icon-button save-button" aria-pressed="${saved.has(route.id)}" data-action="save" aria-label="Guardar ruta">
            ${icon('bookmark')}
          </button></div></div>
    </header>
    ${accessBanner(info)}
    <div class="route-layout">
      <section class="map-panel panel" aria-labelledby="map-title">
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
          : `<a class="button secondary track-cta" href="#seguimiento/${route.id}">${icon('target')} Seguir con GPS y SOS</a>`}
        ${info ? '' : `<a class="official" href="${route.official}" target="_blank" rel="noopener">Consultar acceso al sendero ${icon('up')}</a>`}
      </section>
    </div>
    ${compareVariants && !closed ? `<section id="destino-opciones" class="panel sectional-panel" aria-labelledby="destino-title">
      <h2 id="destino-title">¿Qué trazado conviene hoy?</h2>${compareVariants}</section>` : ''}
    ${!info ? '' : closed ? closedSection(info, verifiedLabel()) : '<section class="panel access" data-access aria-labelledby="access-title"></section>'}
    <a class="button secondary planner-link" href="#planificador/${route.id}">${icon('route')} Combinar con otras rutas</a>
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
        ${sourceField('mode')}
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
  coverMap(surface, extent).fitBounds(path, { padding: [46, 44], animate: false })
  return surface
}

// Centrar viaja desde la vista actual (no recarga el mapa ni hace saltar los pines).
function centerMap() {
  if (mapMode === '3d' && terrain) terrain.reset(true)
  else map?.fitBounds(selected.track.map(([lon, lat]) => [lat, lon]), { padding: [46, 44] })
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

// Planear: el mapa primero. Tocar una etiqueta, un sendero o un botón de la lista elige el destino sin recargar el mapa;
// debajo aparecen sus datos, la mejor hora para salir según el modelo y el plan de varias caminatas.
function loadPlan() {
  try {
    const prior = JSON.parse(localStorage.getItem('senda:etapas') || '[]')
    plan = Array.isArray(prior) ? prior.filter(id => routes.has(id)) : []
  } catch {
    plan = []
  }
}

const planTracks = () => plan.map((id, i) => ({ track: routes.get(id).track, color: palette[i % palette.length] }))

function savePlan() {
  try { localStorage.setItem('senda:etapas', JSON.stringify(plan)) } catch { /* El plan dura la sesión. */ }
  renderStages()
  terrain?.setTracks(planTracks())
}

function renderStages() {
  const box = main.querySelector('[data-stages]')
  if (!box) return
  const total = plan.reduce((sum, id) => sum + routes.get(id).distance, 0)
  box.innerHTML = plan.length ? `<ol class="stage-list">${plan.map((id, i) => {
    const route = routes.get(id)
    return `<li><span class="stage-color" style="--stage:${palette[i % palette.length]}"></span>
      <button type="button" class="stage-name" data-pick="${route.id}">${route.name}${route.id !== route.areaId ? ` · ${route.wayName}` : ''}
        <small>${km(route.distance)} ida y vuelta · ${route.difficulty}</small></button>
      <button type="button" class="icon-button" data-action="remove-stage" data-index="${i}" aria-label="Quitar ${route.name} del plan">×</button></li>`
  }).join('')}</ol>
    <p class="metric-note">${plan.length} ${plan.length === 1 ? 'etapa' : 'etapas'} · ${km(total)} de caminata${plan.length > 1 ? ' · traslados aparte' : ''}</p>
    <div class="plan-actions"><button class="button secondary" data-action="export-plan">${icon('download')} GPX del plan</button>
      <a class="button secondary" href="#combinar/${plan[0]}">${icon('route')} Trazar por senderos</a></div>`
    : '<p class="plan-empty">Toca «Agregar al plan» para juntar varias caminatas. El plan queda guardado en este teléfono.</p>'
}

function pick(route, fly = true) {
  const card = main.querySelector('#plan-pick')
  if (!card) return
  main.querySelectorAll('.plan-chips [data-pick]').forEach(chip => chip.setAttribute('aria-pressed', String(chip.dataset.pick === route?.areaId)))
  chosen = route
  if (!route) {
    card.innerHTML = `<p class="plan-empty">${icon('pin')} Toca un destino en el mapa o en la lista para ver su clima y armar tu plan.</p>`
    return
  }
  request?.abort()
  rankingRequest?.abort()
  selected = route
  lastRoute = route.id
  history.replaceState(history.state, '', `#planificador/${route.id}`)
  sarHashGuard.accept(location.hash)
  if (fly) terrain?.select(route)
  const closed = isClosed(route), variants = variantsOf(route)
  card.innerHTML = `<p class="eyebrow">${icon('pin')} ${route.area}</p>
    <div class="summary-top"><h2 id="pick-title">${route.name}</h2><span class="difficulty">${route.difficulty}</span></div>
    ${variants.length > 1 ? `<div class="segmented" role="group" aria-label="Trazado">${variants.map(item =>
      `<button type="button" data-pick="${item.id}" aria-pressed="${item.id === route.id}">${item.wayName}</button>`).join('')}</div>` : ''}
    ${metrics(route)}
    ${accessLine(accessOf(route))}
    <div class="plan-actions">
      <button class="button primary" data-action="add-stage"${closed ? ' disabled' : ''}>${plan.includes(route.id) ? `${icon('check')} En tu plan` : '+ Agregar al plan'}</button>
      <a class="button secondary" href="#ruta/${route.id}">Ficha y cómo llegar ${icon('arrow')}</a>
    </div>
    ${closed ? '<p class="metric-note closed-note">Ruta cerrada: no se calcula la hora de salida.</p>' : `<div class="plan-weather">
      <h3 id="weather-title" tabindex="-1">${icon('cloud')} Mejor hora para salir</h3>${sourceField('mode')}
      <div id="weather-status" role="status" class="weather-status"></div><div id="weather-result"></div></div>`}`
  if (!closed) loadWeather()
}

async function openPlanMap(route) {
  const canvas = main.querySelector('#plan-map'), panel = canvas.parentElement
  const all = [...routes.values()]
  try {
    const { openTerrain, openFlat } = await import('./terreno.mjs')
    const roadLines = accessRoads(access.rutas, roads.rutas)
    const instance = await openTerrain(canvas, route, all, { region: !route, roads: roadLines, onPick: id => pick(routes.get(id)),
      closed: new Set(all.filter(isClosed).map(item => item.id)) })
      .catch(() => openFlat(canvas, all, undefined, roadLines))
    if (!canvas.isConnected) {
      instance?.dispose()
      return
    }
    terrain = instance
    terrain.setTracks(planTracks())
    if (chosen !== route) terrain.select(chosen)  // si eligieron en la lista mientras cargaba
    panel.querySelector('.terrain-status').hidden = true
  } catch {
    if (canvas.isConnected) panel.querySelector('.terrain-status').textContent = 'El mapa no está disponible. Elige el destino en la lista.'
  }
}

function planner(route) {
  loadPlan()
  main.innerHTML = `${heading('Planear')}<div class="plan-layout">
    <section class="panel plan-map" aria-label="Mapa de destinos">
      <div class="terrain-panel plan-terrain">
        <div id="plan-map" role="region" aria-label="Mapa 3D de los destinos. Toca una etiqueta o un sendero para elegirlo."></div>
        <p class="terrain-status" role="status">Cargando el mapa…</p>
        <div class="terrain-actions" role="group" aria-label="Controles del mapa">
          <button data-action="zoom-in" aria-label="Acercar">+</button><button data-action="zoom-out" aria-label="Alejar">−</button>
          <button data-action="view-region" aria-label="Ver todos los destinos">${icon('map')}</button>
        </div>
        <p class="map-attribution"><a href="creditos.html#satelite">Copernicus Sentinel-2 y DEM</a> · <a href="https://www.openstreetmap.org/copyright">© OpenStreetMap</a></p>
      </div>
      <p class="plan-legend"><span><i class="key-road"></i>Carretera desde Huaraz</span><span><i class="key-walk"></i>A pie hasta el inicio</span></p>
      <div class="chip-row plan-chips" role="group" aria-label="Destinos">${destinations().map(item =>
        `<button type="button" data-pick="${item.id}" aria-pressed="false">${item.name}${isClosed(item) ? ' · cerrada' : ''}</button>`).join('')}</div>
    </section>
    <section class="panel plan-pick" id="plan-pick" aria-live="polite"></section>
    <section class="panel plan-stages" aria-labelledby="stages-title"><h2 id="stages-title">Tu plan</h2><div data-stages></div></section></div>`
  renderStages()
  pick(route, false)
  openPlanMap(route)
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
    status.textContent = mode === 'historico' ? 'Condiciones del 15 al 17 de julio de 2024, no de hoy.' : data.meta.aviso || ''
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
    schedule.date = dateOptions.find(date => compareDepartures(forecast, minutes, date, undefined, 'ia', selected.window).length) ?? dateOptions[0]
  }
  const options = compareDepartures(forecast, minutes, schedule.date, undefined, 'ia', selected.window)
  const best = options.reduce((winner, option) => !winner || option.exposure < winner.exposure ? option : winner, null)
  const current = options.find(option => option.hour === schedule.hour) ?? best
  // La salida que elegiría solo el GFS de 27 km, para mostrar si el modelo cambia la hora.
  const gfsBest = compareDepartures(forecast, minutes, schedule.date, undefined, 'gfs', selected.window)
    .reduce((winner, option) => !winner || option.exposure < winner.exposure ? option : winner, null)
  schedule.hour = current?.hour
  document.querySelector('#weather-result').innerHTML = `
    <div class="schedule-controls">
      <p class="access-label" id="day-label">Día</p>
      <div class="chip-row" role="group" aria-labelledby="day-label">${dateOptions.map(date =>
        `<button type="button" data-schedule="date" data-value="${date}" aria-pressed="${date === schedule.date}" aria-label="${labelDay(date)}">${chipDay(date)}</button>`).join('')}</div>
      <p class="access-label" id="pace-label">Ritmo</p>
      <div class="segmented" role="group" aria-labelledby="pace-label">${[['.85', 'Ágil'], ['1', 'Habitual'], ['1.3', 'Pausado']].map(([value, name]) =>
        `<button type="button" data-schedule="pace" data-value="${value}" aria-pressed="${value === schedule.pace}">${name}</button>`).join('')}</div>
      ${current ? `<p class="access-label" id="hour-label">Hora de salida</p>
      <div class="chip-row departures" role="group" aria-labelledby="hour-label">${options.map(option =>
        `<button type="button" data-schedule="hour" data-value="${option.hour}" aria-pressed="${option === current}">${option.hour.slice(11, 16)}${option === best ? '<small>mejor</small>' : ''}</button>`).join('')}</div>` : ''}
    </div>
    ${current ? report(current, best, minutes, gfsBest) : '<p>No hay salidas de ida y vuelta en el horario de comparación para este día y ritmo.</p>'}
    <p class="small-note">El modelo no pronostica lluvia, rayos ni ráfagas: revísalos antes de salir.</p>
    <details class="model-notes"><summary>Cómo se calcula</summary>
      <p>Se comparan salidas desde que llega el transporte hasta un regreso a las 17:00. Gana la de menos frío y viento en
      todo el recorrido; de octubre a abril se evitan las tardes, cuando suelen formarse tormentas.</p>
      <p>Modelo activo: ${forecast.meta.modeloNombre ?? forecast.meta.modeloId}${forecast.meta.modeloEstado === 'provisional' ? ' (provisional)' : ''}.
      ${forecast.meta.modo === 'historico' ? 'GFS oficial de la competencia.' : '<a href="https://open-meteo.com/en/docs/gfs-api">NOAA GFS vía Open-Meteo</a> con su configuración por defecto, muestreado en la grilla de entrada de 0,25°.'}
      El modelo BurrosMX usa ${forecast.meta.modelos} redes de ${forecast.meta.familias} familias para refinar el GFS a una grilla de 3 km.
      El terreno proviene de un modelo de elevación independiente. Cada punto del sendero usa su celda meteorológica más cercana.</p>
    </details>`
}

function report(current, best, minutes, gfsBest) {
  const compareRows = current.steps.filter((step, i, arr) => i % Math.max(1, Math.ceil(arr.length / 6)) === 0 || i === arr.length - 1)
  const notes = current === best ? 'La salida con menos frío y viento.' : `La de menos frío y viento es a las ${best.hour.slice(11, 16)}.`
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
  ['rutas', 'Todas las rutas', 'Fichas, cómo llegar y accesos', 'map'],
  ['modelo', 'Nuestro modelo y los datos', 'Del GFS de 27 km a 3 km con los datos del hackathon', 'info'],
  ['comparar', 'GFS y modelo lado a lado', 'Incluye INIT53, el modelo enviado a Kaggle', 'layers'],
  ['expediciones', 'Expediciones', 'Tus rutas guardadas', 'bookmark'],
]

function more() {
  main.innerHTML = `${heading('Más secciones')}
    <div class="section-links">
    <a href="#cuenta" class="panel"><span class="section-link-icon">${icon('user')}</span>
    <div><h2>Tu cuenta</h2><p>Sesión, nombre y ficha para el rescate</p></div>${icon('arrow')}</a>${sections.map(([id, name, copy, symbol]) => `
    <a href="#${id}" class="panel"><span class="section-link-icon">${icon(symbol)}</span>
    <div><h2>${name}</h2><p>${copy}</p></div>${icon('arrow')}</a>`).join('')}</div>
    <details class="panel sectional-panel api-settings"${apiBase() ? ' open' : ''}><summary>Servidor de pronóstico</summary>
      <form id="api-form"><p class="small-note">En la web es este mismo servidor. En Android, la dirección del servidor que ejecuta el modelo (HTTPS, o http://127.0.0.1:8000 con <code>adb reverse tcp:8000 tcp:8000</code>).</p>
      <div class="field"><label for="api-base">Dirección</label><input id="api-base" type="url" inputmode="url" placeholder="Este mismo servidor" value="${apiBase()}"></div>
      <div class="hero-actions"><button class="button primary">Guardar y probar</button><button type="button" class="button secondary" id="api-reset">Predeterminada</button></div>
      <p role="status" class="weather-status"></p></form></details>`
  const form = main.querySelector('#api-form'), status = form.querySelector('[role=status]'), input = form.querySelector('#api-base')
  const check = async () => {
    status.textContent = 'Probando la conexión…'
    try {
      const data = await fetch(apiUrl('api/meteo/status'), { cache: 'no-store' }).then(response => response.json())
      status.textContent = `Conectado. Modelo en vivo: ${data.model?.name ?? '?'}${data.model?.status ? ` (${data.model.status})` : ''}.`
    } catch {
      status.textContent = `Sin respuesta de ${apiBase() || 'este servidor'}.`
    }
  }
  form.addEventListener('submit', event => {
    event.preventDefault()
    try {
      input.value = setApiBase(input.value)
      check()
    } catch (error) {
      status.textContent = error.message
    }
  })
  form.querySelector('#api-reset').addEventListener('click', () => { setApiBase(''); input.value = apiBase(); check() })
}

function model() {
  main.innerHTML = `${heading('Nuestro modelo y los datos', 'Del GFS de 27 km a una grilla de 3 km sobre la Cordillera Blanca.')}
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
      <li>El pronóstico en vivo usa nuestro modelo de Kaggle, INIT53 (0,52746 en el leaderboard público): un ensamble de 214 redes con correctores finales. En <a href="#comparar">GFS vs. modelo</a> también ves la predicción exacta que enviamos para el 15 de julio de 2024.</li>
      <li>El modelo pronostica cada 3 horas, como lo evalúa Kaggle. Las horas intermedias se interpolan entre esas salidas.</li>
      <li>Cada punto del sendero toma su celda de 3 km a la hora en que pasarías por ahí.</li></ol>
      <details class="small-note rank-method"><summary>Qué tan confiable es</summary>
        <p>El score de Kaggle mide el error frente a WRF en julio de 2024, no en el clima de hoy, y las horas interpoladas no se evaluaron. Por eso la app muestra siempre el GFS al lado. Lluvia, rayos y ráfagas quedan fuera del modelo.</p></details>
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

function explorer(route) {
  main.innerHTML = `${heading('Explorador meteo', 'Toca un punto del sendero.')}
    <div class="explorer-layout">
      <section class="panel map-panel" aria-label="Mapa meteorológico">
        <div class="panel-header"><h2>${route.name}</h2></div>
        <div id="mapa" role="region" aria-label="Mapa interactivo de condiciones estimadas"></div>
        <p class="scale-legend" id="map-scale"></p></section>
      <section id="explorer" class="panel sectional-panel" aria-label="Pronóstico del sendero">
        <div class="field"><label for="explorer-destino">Destino</label><select id="explorer-destino">${optionsFor(destinations(), route.areaId)}</select></div>
        ${sourceField('explorer-fuente')}<p role="status" class="weather-status"></p><div data-explorer></div>
      </section>
    </div>`
  map = drawMap(route)
  const overlay = L.layerGroup().addTo(map)
  const updateMap = (points, active, select) => {
    const values = points.map(point => point.value)
    const low = Math.min(...values), range = Math.max(...values) - low || 1
    const colors = ['#175646', '#655713', '#8e4318']
    const cut = k => number.format(low + range * k / 3)
    main.querySelector('#map-scale').innerHTML = colors.map((color, k) => `<span><i style="background:${color}"></i>${cut(k)}–${cut(k + 1)}</span>`).join('') +
      ` ${points[0].unit}`
    overlay.clearLayers()
    points.forEach(({ lat, lon, value, unit }, index) => {
      const color = colors[Math.min(2, Math.floor(3 * (value - low) / range))]
      L.circleMarker([lat, lon], { radius: index === active ? 9 : 5, weight: 2,
        color: '#fff', fillColor: color, fillOpacity: 1 }).bindTooltip(`${number.format(value)} ${unit}`)
        .on('click', () => select(index)).addTo(overlay)
    })
  }
  request = new AbortController()
  mountExplorer(main.querySelector('#explorer'), route, request.signal, updateMap)
}

// Clima: mapa del pronóstico en vivo (modelo de 3 km o GFS) hora por hora y la serie de 72 h en el lugar que toques.
function weather() {
  main.innerHTML = `${heading('Clima', 'Pronóstico de montaña a 3 km para los próximos 3 días.')}
    <div id="clima"></div>
    <div class="section-links"><a href="#ventanas" class="panel"><span class="section-link-icon">${icon('clock')}</span>
      <div><h2>Ventanas de salida</h2><p>La ruta con menos frío y viento</p></div>${icon('arrow')}</a>
      <a href="#meteo" class="panel"><span class="section-link-icon">${icon('route')}</span>
      <div><h2>Por punto del sendero</h2><p>El clima en cada tramo, hora por hora</p></div>${icon('arrow')}</a></div>`
  request = new AbortController()
  map = mountWeather(main.querySelector('#clima'), destinations().map(route => ({
    name: route.name, lon: route.track.at(-1)[0], lat: route.track.at(-1)[1], track: route.track.map(([lon, lat]) => [lat, lon])
  })), request.signal)
}

function comparator() {
  main.innerHTML = `${heading('GFS vs. modelo', 'La misma hora y región a 27 km y a 3 km, con una sola escala de color.')}<div id="comparador"></div>`
  request = new AbortController()
  ;[map, comparisonMap] = mountComparator(main.querySelector('#comparador'),
    destinations().map(route => route.track.map(([lon, lat]) => [lat, lon])), request.signal)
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
  if (signedIn === false) {
    document.querySelectorAll('.bottom-nav').forEach(nav => { nav.hidden = true })
    document.body.classList.remove('compact-header')
    mountLogin(main, accountServices)
    document.title = 'Entrar · AndesGuard AI'
    if (focus) main.querySelector('#page-title').focus()
    return
  }
  const [fragment, query] = location.hash.slice(1).split('?')
  const [page = 'perfiles', id] = fragment.split('/').filter(Boolean)
  // Cada rol ve solo su sección: el senderista no entra a AndesSAR ni el rescatista a Senda (#cuenta es de las dos).
  const rescuer = role === 'rescuer'
  if (role && page !== 'cuenta' && (page === 'perfiles' || isSarPage(page) !== rescuer)) {
    history.replaceState(history.state, '', rescuer ? '#sar' : '#inicio')
    return navigate(focus)
  }
  if (role) section = rescuer ? 'sar' : 'senda'
  else if (isSarPage(page)) section = 'sar'
  else if (!['perfiles', 'cuenta'].includes(page)) section = 'senda'
  const sarNav = isSarPage(page) || (page === 'cuenta' && section === 'sar')
  const bottomNav = document.querySelector('.bottom-nav')
  bottomNav.hidden = page === 'perfiles' || sarNav
  document.body.classList.toggle('compact-header', COMPACT.includes(page))
  document.querySelector('.ag-sar-nav').hidden = !sarNav
  // Lo urgente siempre a la vista: número de SOS abiertos en la pestaña SOS de AndesSAR.
  const counts = sarNav ? rescueCounts() : null
  counts?.then(c => {
    const badge = document.getElementById('sar-sos-badge')
    badge.hidden = !c?.sos
    badge.textContent = c?.sos ? String(c.sos) : ''
  })
  selected = routes.get(id) || routes.get(lastRoute)
  if (page === 'ruta' || (page === 'planificador' && id)) lastRoute = selected.id
  const area = routes.get(selected.areaId)
  const navPage = ['sar-meteo','sar-ventanas','sar-equipos','sar-informes'].includes(page) ? 'sar-mas' : page === 'ruta' ? 'rutas' : page === 'guardadas' ? 'expediciones' :
    ['combinar', 'informe'].includes(page) ? 'planificador' : ['ventanas', 'meteo'].includes(page) ? 'clima' : page === 'cuenta' ? (sarNav ? 'sar-mas' : 'mas') : page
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
      renderSarHome(main, counts)
      break
    case 'sar-sos':
      disposeSarMap = renderSarSos(main, id)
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
      detail(selected)
      break
    case 'planificador':
      planner(id ? selected : undefined)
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
    case 'clima':
      weather()
      break
    case 'meteo':
      explorer(area)
      break
    case 'comparar':
      comparator()
      break
    case 'modelo':
      model()
      break
    case 'mas':
      more()
      break
    case 'seguimiento': {
      // #seguimiento/laguna69?ritmo=normal&opcion=0: la ruta y el plan elegidos en la ficha. La excursión sigue al
      // cambiar de pestaña; esta pantalla solo la muestra.
      main.innerHTML = heading('Seguimiento', 'GPS, aviso de desvío y SOS. Sigue registrando aunque cambies de pestaña.', 'Senda')
      const view = main.appendChild(document.createElement('div'))
      disposeSarMap = mountTracking(view, { routeId: routes.has(id) ? id : null, params: new URLSearchParams(query) })
      break
    }
    case 'cuenta':
      disposeSarMap = mountCuenta(main, heading)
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
  const choice = event.target.closest('[data-schedule]')
  if (choice) {
    const { schedule: key, value } = choice.dataset
    const wasOpen = document.querySelector('#comparison')?.open
    schedule[key] = value
    renderWeather()
    if (wasOpen && document.querySelector('#comparison')) document.querySelector('#comparison').open = true
    main.querySelector(`[data-schedule="${key}"][data-value="${value}"]`)?.focus({ preventScroll: true })
    return
  }
  const destination = event.target.closest('[data-pick]')
  if (destination) {
    pick(routes.get(destination.dataset.pick))
    return
  }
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
      terrain?.showRegion(true)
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
    case 'add-stage':
      if (!plan.includes(selected.id)) {
        plan.push(selected.id)
        savePlan()
        announcement.textContent = `${selected.name} agregada a tu plan.`
        showToast('Agregada a tu plan')
      }
      button.innerHTML = `${icon('check')} En tu plan`
      break
    case 'remove-stage': {
      plan.splice(Number(button.dataset.index), 1)
      savePlan()
      const add = main.querySelector('[data-action=add-stage]')
      if (add && !plan.includes(selected.id)) add.textContent = '+ Agregar al plan'
      break
    }
    case 'export-plan':
      downloadGpx('plan-senda', 'Plan de senderismo en Áncash', plan.map(id => roundTrip(routes.get(id).track)))
      break
  }
})

main.addEventListener('input', event => {
  if (event.target.id === 'profile-position') profilePoint(event.target)
})

main.addEventListener('change', event => {
  const { id, name, value } = event.target
  if (id === 'variant') location.hash = `${location.hash.startsWith('#planificador') ? 'planificador' : 'ruta'}/${value}`
  if (id === 'explorer-destino') location.hash = `${location.hash.startsWith('#comparar') ? 'comparar' : 'meteo'}/${value}`
  if (name === 'mode') loadWeather()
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
  // El ranking solo propone salidas posibles con el transporte de cada ruta.
  for (const route of routes.values()) route.window = startWindow(accessOf(route))
  if (roadsResponse?.ok) roads = await roadsResponse.json()
  await sessionReady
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

// Punto en la pestaña Seguir mientras hay una excursión en curso.
onTrackingChange(() => document.querySelector('[data-nav=seguimiento]')?.toggleAttribute('data-activo', trackingActive()))
