// GFS (~27 km) frente al modelo (~3 km): la misma variable, hora y región en dos mapas sincronizados con una sola escala
// de color. Las grillas llegan completas de /api/meteo/grid; cada cuadro es una celda tal cual, sin interpolar.
import { apiUrl, offlineMessage } from './api.mjs'
import { cellEdges, requestGrid } from './sar/weather-grid.mjs'

export const REGION = [[-10.02, -77.96], [-8.87, -77.04]]  // ponytail: el recuadro de region.json (teselas sin conexión)
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]
export const VARIABLES = {
  temperature_c: { label: 'Temperatura', unit: '°C', factor: 1 },
  humidity_pct: { label: 'Humedad relativa', unit: '%', factor: 1 },
  wind_speed_mps: { label: 'Viento', unit: 'km/h', factor: 3.6 },
}
// init53: el modelo enviado a Kaggle con el GFS oficial (solo 15 jul 2024). vivo: GFS actual con el modelo activo del servidor.
const SOURCES = {
  init53: { mode: 'historico', model: 'init53', label: 'INIT53 · Kaggle' },
  vivo: { mode: 'vivo', label: 'En vivo' },
}
const n = new Intl.NumberFormat('es-PE', { maximumFractionDigits: 1 })
const day = new Intl.DateTimeFormat('es-PE', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'America/Lima' })
const clock = new Intl.DateTimeFormat('es-PE', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'America/Lima' })
const hourLabel = iso => `${day.format(new Date(iso))} · ${clock.format(new Date(iso))} Perú (${iso.slice(11, 13)} UTC)`

export function color(t) {
  const x = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1), k = Math.min(VIRIDIS.length - 2, Math.floor(x)), f = x - k
  return VIRIDIS[k].map((c, i) => Math.round(c + (VIRIDIS[k + 1][i] - c) * f))
}

// Escala común: mínimo y máximo de las celdas con valor de todas las grillas.
export function sharedRange(grids) {
  let min = Infinity, max = -Infinity
  for (const grid of grids) for (const row of grid.values) for (const v of row) {
    if (v !== null) { min = Math.min(min, v); max = Math.max(max, v) }
  }
  if (!Number.isFinite(min)) return null
  return max > min ? { min, max } : { min: min - .5, max: max + .5 }
}

// RGBA con el norte arriba (fila 0 de la imagen = latitud mayor); las celdas sin valor quedan transparentes.
// `paint` es un rango {min, max} (viridis) o una función valor → [r, g, b].
export function pixels(grid, paint) {
  const rows = grid.latitudes.length, cols = grid.longitudes.length, out = new Uint8ClampedArray(rows * cols * 4)
  const southFirst = grid.latitudes[0] < grid.latitudes.at(-1)
  const toColor = typeof paint === 'function' ? paint : v => color((v - paint.min) / (paint.max - paint.min))
  grid.values.forEach((row, i) => row.forEach((v, j) => {
    if (v !== null) out.set([...toColor(v), 255], ((southFirst ? rows - 1 - i : i) * cols + j) * 4)
  }))
  return out
}

// La grilla como imagen (una celda = un píxel) para L.imageOverlay sobre extent(grid).
export function gridImage(grid, paint) {
  const canvas = Object.assign(document.createElement('canvas'), { width: grid.longitudes.length, height: grid.latitudes.length })
  canvas.getContext('2d').putImageData(new ImageData(pixels(grid, paint), canvas.width, canvas.height), 0, 0)
  return canvas.toDataURL()
}

export function extent(grid) {
  const y = cellEdges(grid.latitudes), x = cellEdges(grid.longitudes)
  return [[Math.min(y[0], y.at(-1)), Math.min(x[0], x.at(-1))], [Math.max(y[0], y.at(-1)), Math.max(x[0], x.at(-1))]]
}

// Índice de la celda de `axis` que contiene v (por bordes a mitad de camino), o -1.
function locator(axis) {
  const e = cellEdges(axis)
  return v => axis.findIndex((_, k) => v >= Math.min(e[k], e[k + 1]) && v <= Math.max(e[k], e[k + 1]))
}

// Valor de la celda que contiene el punto (sin interpolar); null fuera de la grilla o sin valor.
export function cellAt(grid, lat, lon) {
  const i = locator(grid.latitudes)(lat), j = locator(grid.longitudes)(lon)
  return i < 0 || j < 0 ? null : grid.values[i][j]
}

// Recuadro común [[sur, oeste], [norte, este]] de dos extensiones.
export const intersect = ([[s1, w1], [n1, e1]], [[s2, w2], [n2, e2]]) =>
  [[Math.max(s1, s2), Math.max(w1, w2)], [Math.min(n1, n2), Math.min(e1, e2)]]

// `grid` muestreada en el recuadro `area` con píxeles de `step` grados: cada píxel toma el valor de la celda que lo
// contiene (sin interpolar). Las celdas siguen siendo bloques; solo se recortan justo en el borde del recuadro.
export function sample(grid, [[south, west], [north, east]], step) {
  const axis = (from, to) => {
    const count = Math.max(1, Math.round((to - from) / step))
    return Array.from({ length: count }, (_, k) => from + (to - from) * (k + .5) / count)
  }
  const latitudes = axis(south, north), longitudes = axis(west, east)
  const row = locator(grid.latitudes), cols = longitudes.map(locator(grid.longitudes))
  const values = latitudes.map(lat => {
    const i = row(lat)
    return cols.map(j => i < 0 || j < 0 ? null : grid.values[i][j])
  })
  return { latitudes, longitudes, values }
}

// Píxel para dibujar grillas: un sexto de la celda de 3 km, así los bordes de celda quedan nítidos.
export const fineStep = model => Math.abs(model.latitudes[1] - model.latitudes[0]) / 6

// Deja el mapa solo en `area` (donde hay satélite y modelo): tapa lo de afuera con el color de fondo, marca el borde
// y no deja alejarse ni desplazarse fuera de la zona.
export function frameArea(map, area) {
  const L = globalThis.L, [[s, w], [n, e]] = area
  map.createPane('mask').style.zIndex = 420
  L.polygon([[[-89, -179], [-89, 179], [89, 179], [89, -179]], [[s, w], [n, w], [n, e], [s, e]]], {
    pane: 'mask', interactive: false, fillColor: '#d7e1d9', fillOpacity: 1, color: '#fffef9', weight: 1.5, opacity: .9
  }).addTo(map)
  const bounds = L.latLngBounds(area)
  map.setMaxBounds(bounds.pad(.12))
  map.setMinZoom(map.getBoundsZoom(bounds) - .5)
  map.fitBounds(bounds, { animate: false })
}

// Horas de validez cada 3 h (00, 03 … 21 UTC, las que evalúa Kaggle) desde la hora en curso.
export function threeHourly(now, count) {
  const t = new Date(now)
  t.setUTCMinutes(0, 0, 0)
  t.setUTCHours(Math.ceil(t.getUTCHours() / 3) * 3)
  return Array.from({ length: count }, (_, k) => new Date(+t + k * 3 * 3600e3).toISOString().replace('.000Z', 'Z'))
}

// Monta el comparador en `root`. Devuelve los dos mapas de Leaflet (quien navega los elimina); las consultas se cancelan con `signal`.
export function mountComparator(root, tracks, signal) {
  const L = globalThis.L
  root.innerHTML = `<section class="panel sectional-panel">
      <div class="schedule-controls">
        <label for="cmp-fuente">Datos<select id="cmp-fuente">${Object.entries(SOURCES).map(([k, s]) => `<option value="${k}">${s.label}</option>`).join('')}</select></label>
        <label for="cmp-variable">Variable<select id="cmp-variable">${Object.entries(VARIABLES).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join('')}</select></label>
        <label for="cmp-hora">Hora<select id="cmp-hora"></select></label>
      </div>
      <p role="status" class="weather-status"></p>
    </section>
    <div class="compare-grid">
      <figure class="panel compare-pane"><figcaption><strong>GFS nativo · ~27 km</strong><small data-meta="gfs"></small></figcaption><div id="cmp-gfs" class="compare-map"></div></figure>
      <figure class="panel compare-pane"><figcaption><strong data-title="ia">Modelo · ~3 km</strong><small data-meta="ia"></small></figcaption><div id="cmp-ia" class="compare-map"></div></figure>
    </div>
    <div class="panel compare-legend"><div class="compare-ramp" style="background:linear-gradient(90deg,${VIRIDIS.map(c => `rgb(${c})`).join(',')})"></div>
      <p><span data-legend="min"></span><span data-legend="unit">Misma escala en ambos mapas</span><span data-legend="max"></span></p>
      <p class="compare-readout" aria-live="polite">Toca un mapa para leer la misma posición en las dos grillas.</p></div>
    <details class="panel small-note compare-notes"><summary>Qué estás viendo</summary>
      <p>Cada cuadro es una celda de la grilla: 17 × 13 en GFS y 70 × 35 en el modelo. Ambos mapas muestran la misma hora, región y escala de color. Las líneas blancas son los senderos de Senda. No son mediciones en el terreno: lluvia, rayos y ráfagas quedan fuera del modelo.</p>
      <p><b>Modelo de Kaggle (INIT53):</b> la predicción que enviamos a la competencia (0,52746 en el leaderboard público) con el GFS oficial del 15 de julio de 2024, cada 3 h como la evalúa Kaggle. El servidor aplica los correctores finales de INIT53 a la salida archivada del ensamble neuronal.</p>
      <p><b>En vivo:</b> el GFS actual de NOAA vía Open-Meteo con el modelo activo del servidor; su nombre y estado aparecen sobre el mapa.</p></details>`
  const $ = selector => root.querySelector(selector)
  const status = $('[role=status]'), source = $('#cmp-fuente'), variable = $('#cmp-variable'), hour = $('#cmp-hora')
  const maps = ['#cmp-gfs', '#cmp-ia'].map((id, k) => {
    const map = L.map($(id), { zoomControl: false, attributionControl: k === 1, zoomSnap: .25, scrollWheelZoom: false, maxZoom: 13 })
    if (k === 1) map.attributionControl.setPrefix(false).addAttribution('Copernicus Sentinel-2 · <a href="creditos.html">Fuentes</a>')
    else L.control.zoom({ position: 'topleft', zoomInTitle: 'Acercar', zoomOutTitle: 'Alejar' }).addTo(map)
    L.tileLayer('teselas/satelite/{z}/{x}/{y}.webp', { bounds: REGION, minZoom: 6, maxNativeZoom: 13, noWrap: true }).addTo(map)
    map.createPane('trails').style.zIndex = 450
    for (const track of tracks) {
      L.polyline(track, { pane: 'trails', color: '#fff', weight: 3, opacity: .95, interactive: false }).addTo(map)
    }
    map.fitBounds(REGION, { animate: false })
    return map
  })
  let syncing = false
  maps.forEach((map, k) => map.on('move', () => {
    if (syncing) return
    syncing = true
    maps[1 - k].setView(map.getCenter(), map.getZoom(), { animate: false })
    syncing = false
  }))

  let info = {}, grids, overlays = [], marks = [], point, fitted = false, controller, generation = 0
  const clear = () => { overlays.forEach(o => o.remove()); overlays = []; grids = undefined }

  function fillHours() {
    const times = source.value === 'init53' ? info.kaggle_model?.times ?? [] : threeHourly(Date.now(), 24)
    hour.innerHTML = times.map(t => `<option value="${t}">${hourLabel(t)}</option>`).join('')
    if (source.value === 'init53') hour.value = times.find(t => t.includes('T12:')) ?? times[0] ?? ''
  }

  function readout() {
    marks.forEach(m => m.remove())
    if (!point || !grids) return
    marks = maps.map(map => L.circleMarker(point, { radius: 7, weight: 3, color: '#fff', fillColor: '#8f4219', fillOpacity: 1, interactive: false }).addTo(map))
    const v = VARIABLES[variable.value], [g, a] = grids.map(grid => cellAt(grid, point.lat, point.lng))
    const show = value => value === null ? 'sin dato' : `${n.format(value * v.factor)} ${v.unit}`
    $('.compare-readout').textContent = `${v.label} en ${point.lat.toFixed(3)}°, ${point.lng.toFixed(3)}°: GFS ${show(g)} · modelo ${show(a)}` +
      (g !== null && a !== null ? ` · diferencia ${n.format((a - g) * v.factor)} ${v.unit}` : '')
  }

  function draw(gfs, ia) {
    // Misma extensión en los dos mapas: donde hay satélite y modelo. La escala sale solo de lo que se ve.
    const area = intersect(REGION, extent(ia)), shown = [gfs, ia].map(grid => sample(grid, area, fineStep(ia)))
    const v = VARIABLES[variable.value], range = sharedRange(shown)
    if (!range) throw new Error('Las grillas no traen valores.')
    clear()
    grids = [gfs, ia]
    overlays = shown.map((grid, k) => L.imageOverlay(gridImage(grid, range), area, { opacity: .85, interactive: false, className: 'grid-cells' }).addTo(maps[k]))
    if (!fitted) {
      maps.forEach(map => frameArea(map, area))
      fitted = true
    }
    $('[data-legend=min]').textContent = `${n.format(range.min * v.factor)} ${v.unit}`
    $('[data-legend=max]').textContent = `${n.format(range.max * v.factor)} ${v.unit}`
    const kaggle = source.value === 'init53'
    const model = info.model?.status === 'provisional' ? `${info.model.name} (provisional)` : info.model?.name ?? 'Modelo activo'
    $('[data-title=ia]').textContent = `${kaggle ? 'INIT53 · modelo de Kaggle' : model} · ~3 km`
    $('[data-meta=gfs]').textContent = `${gfs.meta.data_source} · ${gfs.latitudes.length} × ${gfs.longitudes.length} celdas`
    $('[data-meta=ia]').textContent = `${ia.meta.model_version} · ${ia.latitudes.length} × ${ia.longitudes.length} celdas`
    const notes = [kaggle ? 'Datos de la competencia, no un pronóstico actual.' : 'Pronóstico en vivo.',
      ia.meta.stale || gfs.meta.stale ? 'GFS guardado anterior: datos antiguos.' : '',
      !kaggle && info.model?.status === 'provisional' ? 'El modelo en vivo es provisional mientras integramos INIT53 completo.' : '']
    status.textContent = `${hourLabel(ia.meta.time)} · ${notes.filter(Boolean).join(' ')}`
    readout()
  }

  async function refresh() {
    const id = ++generation, s = SOURCES[source.value], time = hour.value
    controller?.abort()
    controller = new AbortController()
    if (!time) {
      clear()
      status.textContent = info.offline ? offlineMessage() : 'El servidor no informa las horas del modelo de Kaggle (necesita data/test.npz y models/init53).'
      return
    }
    status.textContent = 'Consultando GFS y modelo…'
    const base = { mode: s.mode, variable: variable.value, time }
    try {
      const pair = await Promise.all([requestGrid({ ...base, source: 'gfs' }, controller.signal),
        requestGrid({ ...base, source: 'ia', ...(s.model && { model: s.model }) }, controller.signal)])
      if (id === generation && !signal.aborted) draw(...pair)
    } catch (error) {
      if (id !== generation || signal.aborted) return
      clear()
      readout()
      status.textContent = navigator.onLine === false ? 'Estás sin conexión: el comparador necesita el servidor de pronóstico.' : error.message
    }
  }

  signal.addEventListener('abort', () => controller?.abort(), { once: true })
  maps.forEach(map => map.on('click', event => { point = event.latlng; readout() }))
  source.addEventListener('change', () => { fillHours(); refresh() })
  variable.addEventListener('change', refresh)
  hour.addEventListener('change', refresh)
  status.textContent = 'Consultando el servidor…'
  fetch(apiUrl('api/meteo/status'), { signal }).then(response => response.json()).catch(() => ({ offline: true })).then(data => {
    if (signal.aborted) return
    info = data
    fillHours()
    refresh()
  })
  return maps
}
