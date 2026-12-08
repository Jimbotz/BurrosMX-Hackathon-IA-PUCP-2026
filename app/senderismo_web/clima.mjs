// Clima en vivo: el pronóstico del modelo (~3 km) y del GFS (~27 km) sobre el mapa, hora por hora durante 72 h, y en un
// lugar (un destino, tu ubicación o donde toques) la serie de las dos fuentes. Todo sale del servidor: GFS de NOAA vía
// Open-Meteo y el modelo activo (/api/meteo/grid y /api/meteo/puntos). Las escalas son fijas para que el color cambie
// con la hora y entre fuentes; cada cuadro del mapa es una celda tal cual, sin interpolar.
import { apiUrl, offlineMessage } from './api.mjs'
import { REGION, extent, fineStep, frameArea, gridImage, intersect, sample } from './comparador.mjs'
import { requestGrid } from './sar/weather-grid.mjs'
import { pointSeries } from './services/weather.mjs'
import { coverMap } from './mapa-base.mjs'

export const HOURS = 72  // lo máximo que admite /api/meteo/puntos (ANDESGUARD_MAX_FORECAST_HOURS)

// La API entrega °C, m/s y %; se muestran °C, km/h y %. min, mid y max van en unidades de la API.
export const VARS = {
  temperature_c: { label: 'Temperatura', unit: '°C', factor: 1, min: -12, mid: 0, max: 24 },
  wind_speed_mps: { label: 'Viento', unit: 'km/h', factor: 3.6, min: 0, max: 15, stops: ['#eef5d6', '#b9dc9a', '#6fb27f', '#2f8a66', '#14523f'] },
  humidity_pct: { label: 'Humedad', unit: '%', factor: 1, min: 0, max: 100, stops: ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'] },
}
// Temperatura divergente en 0 °C (azul bajo cero, rojo templado, gris al congelar); viento en los verdes de la app y
// humedad en azules, para que no se confundan.
const COLD = ['#0e3d7e', '#2370cd', '#84b9f3', '#efefef']
const WARM = ['#efefef', '#f4a582', '#ec4647', '#8f1d21']
// Líneas de la gráfica; el par pasa el validador de paletas sobre el fondo #fffef9. GFS además va punteado.
export const LINES = { ia: '#1f7f5c', gfs: '#c0651f' }

const n = new Intl.NumberFormat('es-PE', { maximumFractionDigits: 1 })
const whole = new Intl.NumberFormat('es-PE', { maximumFractionDigits: 0 })
const weekday = new Intl.DateTimeFormat('es-PE', { weekday: 'short', timeZone: 'America/Lima' })
const day = new Intl.DateTimeFormat('es-PE', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'America/Lima' })
const clock = new Intl.DateTimeFormat('es-PE', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'America/Lima' })
const when = iso => `${weekday.format(new Date(iso))} ${clock.format(new Date(iso))}`
const show = (variable, value) => value === null ? 'sin dato' : `${n.format(value)} ${VARS[variable].unit}`

const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))
function ramp(stops, t) {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k
  const a = hex(stops[k]), b = hex(stops[k + 1])
  return a.map((c, i) => Math.round(c + (b[i] - c) * f))
}

// Color de un valor (unidades de la API) en la escala fija de su variable.
export function shade(variable, v) {
  const s = VARS[variable]
  if (s.mid === undefined) return ramp(s.stops, (v - s.min) / (s.max - s.min))
  return v < s.mid ? ramp(COLD, (v - s.min) / (s.mid - s.min)) : ramp(WARM, (v - s.mid) / (s.max - s.mid))
}

// La misma escala como degradado CSS para la leyenda.
export function gradient(variable) {
  const s = VARS[variable]
  if (s.mid === undefined) return `linear-gradient(90deg, ${s.stops.join(', ')})`
  const m = 100 * (s.mid - s.min) / (s.max - s.min)
  const at = (stops, from, to) => stops.map((c, i) => `${c} ${+(from + (to - from) * i / (stops.length - 1)).toFixed(1)}%`)
  return `linear-gradient(90deg, ${[...at(COLD, 0, m), ...at(WARM, m, 100).slice(1)].join(', ')})`
}

// Fecha y hora de Perú (UTC−5, sin horario de verano) de una hora UTC de la API.
export function peru(iso) {
  const t = new Date(Date.parse(iso) - 5 * 3600e3)
  return { date: t.toISOString().slice(0, 10), hour: t.getUTCHours() }
}
export const daysOf = times => [...new Set(times.map(t => peru(t).date))]

// Índice de `times` para ese día y hora de Perú; si esa hora no está (ya pasó o queda después del último GFS), la más
// cercana del mismo día. −1 si el día no está.
export function timeIndex(times, date, hour) {
  let best = -1
  times.forEach((t, i) => {
    const p = peru(t)
    if (p.date === date && (best < 0 || Math.abs(p.hour - hour) < Math.abs(peru(times[best]).hour - hour))) best = i
  })
  return best
}

// Horas en punto (UTC, formato de la API) desde la hora en curso.
export function hoursFrom(now, count) {
  const t = new Date(now)
  t.setUTCMinutes(0, 0, 0)
  return Array.from({ length: count }, (_, k) => new Date(+t + k * 3600e3).toISOString().replace('.000Z', 'Z'))
}

// Serie de una fuente ('ia' o 'gfs') en unidades de pantalla; null donde falta.
export function track(series, variable, source) {
  const f = VARS[variable].factor
  return series.map(s => s[source]?.[variable] == null ? null : s[source][variable] * f)
}

// Mínimo y máximo de una serie con su posición; null si no hay valores.
export function extremes(values) {
  let min = null, max = null
  values.forEach((v, i) => {
    if (v === null) return
    if (min === null || v < values[min]) min = i
    if (max === null || v > values[max]) max = i
  })
  return min === null ? null : { min, max }
}

function niceStep(raw) {
  if (!(raw > 0)) return 1
  const m = 10 ** Math.floor(Math.log10(raw))
  return [1, 2, 5, 10].map(k => k * m).find(k => k >= raw)
}

const W = 340, H = 170, PAD = { l: 34, r: 10, t: 10, b: 24 }
const plotX = (i, count) => PAD.l + (W - PAD.l - PAD.r) * i / Math.max(1, count - 1)
// Posición en la serie (0…count−1) de una x del gráfico en unidades del viewBox.
export const indexAt = (x, count) => Math.round(Math.min(1, Math.max(0, (x - PAD.l) / (W - PAD.l - PAD.r))) * (count - 1))

// Gráfica de líneas: modelo (continua) y GFS (punteada), un solo eje, cursor en `index`. Devuelve el <svg>.
export function chart(series, variable, index) {
  const ia = track(series, variable, 'ia'), gfs = track(series, variable, 'gfs')
  const all = [...ia, ...gfs].filter(v => v !== null)
  if (!all.length) return ''
  const step = niceStep((Math.max(...all) - Math.min(...all)) / 3)
  const lo = Math.floor(Math.min(...all) / step) * step
  const hi = Math.max(lo + step, Math.ceil(Math.max(...all) / step) * step)
  const x = i => plotX(i, series.length).toFixed(1)
  const y = v => (PAD.t + (H - PAD.t - PAD.b) * (1 - (v - lo) / (hi - lo))).toFixed(1)
  const path = values => values.map((v, i) => v === null ? '' : `${i && values[i - 1] !== null ? 'L' : 'M'}${x(i)},${y(v)}`).join('')
  const grid = []
  for (let v = lo; v <= hi + step / 2; v += step) {
    const strong = variable === 'temperature_c' && Math.abs(v) < 1e-9
    grid.push(`<line x1="${PAD.l}" x2="${W - PAD.r}" y1="${y(v)}" y2="${y(v)}" class="${strong ? 'wx-zero' : 'wx-grid'}"/>`,
      `<text x="${PAD.l - 6}" y="${y(v)}" class="wx-ylabel">${whole.format(v)}</text>`)
  }
  // Marcas cada 12 h de Perú (UTC−5): a medianoche el día, a mediodía la hora.
  const ticks = series.flatMap((s, i) => {
    const local = (Number(s.time.slice(11, 13)) + 19) % 24
    if (local % 12) return []
    return [`<line x1="${x(i)}" x2="${x(i)}" y1="${PAD.t}" y2="${H - PAD.b}" class="wx-grid"/>`,
      `<text x="${x(i)}" y="${H - 6}" class="wx-xlabel">${local ? '12:00' : weekday.format(new Date(s.time))}</text>`]
  })
  const dot = (values, source) => values[index] == null ? '' : `<circle cx="${x(index)}" cy="${y(values[index])}" r="4.5" fill="${LINES[source]}" stroke="#fffef9" stroke-width="2"/>`
  const range = values => { const e = extremes(values); return e ? `entre ${show(variable, values[e.min])} y ${show(variable, values[e.max])}` : 'sin datos' }
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${VARS[variable].label} en las próximas ${series.length} horas: modelo ${range(ia)}, GFS ${range(gfs)}.">
    ${grid.join('')}${ticks.join('')}
    <path d="${path(gfs)}" fill="none" stroke="${LINES.gfs}" stroke-width="2" stroke-dasharray="5 4" stroke-linejoin="round"/>
    <path d="${path(ia)}" fill="none" stroke="${LINES.ia}" stroke-width="2" stroke-linejoin="round"/>
    <line x1="${x(index)}" x2="${x(index)}" y1="${PAD.t}" y2="${H - PAD.b}" class="wx-cursor"/>${dot(gfs, 'gfs')}${dot(ia, 'ia')}
  </svg>`
}

const pin = '<svg class="icon" aria-hidden="true"><use href="#i-locate"/></svg>'

// Monta la pantalla en `root`. places: [{ name, lat, lon, track: [[lat, lon]…] }]. Devuelve el mapa de Leaflet (quien navega lo
// elimina); las consultas se cancelan con `signal`.
export function mountWeather(root, places, signal) {
  const L = globalThis.L
  root.innerHTML = `<section class="panel wx-panel" aria-label="Mapa del pronóstico">
      <div class="segmented wx-vars" role="group" aria-label="Variable">${Object.entries(VARS).map(([k, v]) =>
        `<button type="button" data-var="${k}" aria-pressed="${k === 'temperature_c'}">${v.label}</button>`).join('')}</div>
      <div class="wx-stage">
        <div id="wx-map" role="region" aria-label="Mapa del pronóstico. Toca un lugar para ver sus próximas 72 horas."></div>
        <div class="segmented wx-source" role="group" aria-label="Fuente del mapa">
          <button type="button" data-source="ia" aria-pressed="true">Modelo 3 km</button>
          <button type="button" data-source="gfs" aria-pressed="false">GFS 27 km</button>
        </div>
      </div>
      <div class="chip-row wx-days" role="group" aria-label="Día"></div>
      <div class="wx-time">
        <button type="button" class="icon-button" data-step="-1" aria-label="Hora anterior">‹</button>
        <div class="wx-slider">
          <input id="wx-hour" type="range" min="0" max="23" step="1" value="0" aria-label="Hora en Perú" disabled>
          <div class="wx-ticks" aria-hidden="true">${[0, 6, 12, 18, 23].map(h => `<span style="--at:${h / 23}">${h} h</span>`).join('')}</div>
        </div>
        <button type="button" class="icon-button" data-step="1" aria-label="Hora siguiente">›</button>
      </div>
      <p class="wx-when"><strong data-when>—</strong><span data-lead></span></p>
      <div class="wx-legend"><span data-min></span><i data-ramp></i><span data-max></span></div>
      <p role="status" class="weather-status"></p>
    </section>
    <section class="panel wx-point" aria-labelledby="wx-point-title">
      <h2 id="wx-point-title">Pronóstico en un lugar</h2>
      <p class="small-note">Toca el mapa o elige un lugar. Ves hasta ${HOURS} horas del modelo y del GFS.</p>
      <div class="chip-row" role="group" aria-label="Lugares">
        ${navigator.geolocation ? `<button type="button" data-here aria-pressed="false">${pin} Mi ubicación</button>` : ''}
        ${places.map((p, i) => `<button type="button" data-place="${i}" aria-pressed="false">${p.name}</button>`).join('')}
      </div>
      <div data-point aria-live="polite"></div>
    </section>`
  const $ = selector => root.querySelector(selector)
  const status = $('[role=status]'), slider = $('#wx-hour'), pointBox = $('[data-point]')
  const map = L.map($('#wx-map'), { zoomControl: false, zoomSnap: .25, scrollWheelZoom: false, maxZoom: 13 })
  map.attributionControl.setPrefix(false).addAttribution('Copernicus Sentinel-2 · NOAA GFS vía Open-Meteo')
  L.control.zoom({ position: 'bottomright', zoomInTitle: 'Acercar', zoomOutTitle: 'Alejar' }).addTo(map)
  L.tileLayer('teselas/satelite/{z}/{x}/{y}.webp', { bounds: REGION, minZoom: 6, maxNativeZoom: 13, noWrap: true }).addTo(map)
  map.createPane('trails').style.zIndex = 450
  for (const place of places) L.polyline(place.track, { pane: 'trails', color: '#fff', weight: 2.5, opacity: .95, interactive: false }).addTo(map)
  coverMap(map, REGION).fitBounds(REGION, { animate: false })

  let variable = 'temperature_c', source = 'ia', index = 0, times = [], info = {}
  let overlay, marker, point, data, fitted = false, gridRequest, pointRequest, generation = 0
  const cache = new Map()  // `${variable}|${time}` → [gfs, ia]

  function setPressed(selector, active) {
    root.querySelectorAll(selector).forEach(button => button.setAttribute('aria-pressed', String(button === active)))
  }

  function showWhen() {
    const t = times[index]
    if (!t) return
    $('[data-when]').textContent = `${day.format(new Date(t))} · ${clock.format(new Date(t))}`
    $('[data-lead]').textContent = index ? ` · en ${index} h` : ' · ahora'
  }

  function draw(pair) {
    const v = VARS[variable], grid = pair[source === 'gfs' ? 0 : 1]
    // Solo donde hay satélite y modelo: las celdas se recortan justo en ese borde y lo de afuera queda tapado.
    const area = intersect(REGION, extent(pair[1]))
    overlay?.remove()
    overlay = L.imageOverlay(gridImage(sample(grid, area, fineStep(pair[1])), value => shade(variable, value)), area,
      { opacity: .72, interactive: false, className: 'grid-cells' }).addTo(map)
    if (!fitted) {
      frameArea(map, area)
      fitted = true
    }
    $('[data-ramp]').style.background = gradient(variable)
    $('[data-min]').textContent = `${whole.format(v.min * v.factor)}${v.mid === undefined ? '' : ' o menos'}`
    $('[data-max]').textContent = `${whole.format(v.max * v.factor)} ${v.unit}${v.mid === undefined ? '' : ' o más'}`
    const model = info.model?.name ?? 'Modelo activo'
    // Corrida del GFS de 0,25° (la API la da por modelo de Open-Meteo: {ncep_gfs025: …}).
    const runs = pair[1].meta.gfs_run_initialisation, run = typeof runs === 'string' ? runs : runs?.ncep_gfs025 ?? Object.values(runs ?? {})[0]
    status.textContent = [source === 'ia' ? `${model}${info.model?.status === 'provisional' ? ' (provisional)' : ''} · celdas de 3 km` : 'GFS sin el modelo · celdas de 27 km',
      run ? `GFS de NOAA, corrida del ${day.format(new Date(run))} ${clock.format(new Date(run))}` : '',
      pair[1].meta.stale ? 'GFS guardado anterior: datos antiguos.' : ''].filter(Boolean).join(' · ')
  }

  async function load() {
    const id = ++generation, time = times[index], key = `${variable}|${time}`
    showWhen()
    renderPoint()
    if (!time) return
    if (cache.has(key)) return draw(cache.get(key))
    gridRequest?.abort()
    gridRequest = new AbortController()
    status.textContent = 'Consultando el pronóstico…'
    try {
      const base = { mode: 'vivo', variable, time }
      const pair = await Promise.all([requestGrid({ ...base, source: 'gfs' }, gridRequest.signal), requestGrid({ ...base, source: 'ia' }, gridRequest.signal)])
      if (cache.size > 60) cache.delete(cache.keys().next().value)
      cache.set(key, pair)
      if (id === generation && !signal.aborted) draw(pair)
    } catch (error) {
      if (id !== generation || signal.aborted) return
      overlay?.remove()
      overlay = undefined
      status.textContent = error.message
    }
  }

  // Lo que ve la persona en el lugar elegido: la hora del mapa en grande, el rango de 72 h y la gráfica de las dos fuentes.
  function renderPoint() {
    if (!point) return
    if (!data) {
      pointBox.innerHTML = `<p class="weather-status">${point.error ?? `Consultando ${point.name ?? 'el punto'}…`}</p>`
      return
    }
    const [p] = data.points, series = p.series, v = VARS[variable]
    const at = Math.max(0, series.findIndex(s => s.time === times[index]))
    const ia = track(series, variable, 'ia'), gfs = track(series, variable, 'gfs')
    const main = p.coverage.ia ? ia : gfs, e = extremes(main)
    const place = point.name ?? `${point.lat.toFixed(3)}°, ${point.lon.toFixed(3)}°`
    const cell = p.cells.ia ? ` · celda de 3 km a ${whole.format(p.cells.ia.elevation_m)} m de altura media` : ''
    const rows = series.filter((_, i) => i % 3 === 0)
    pointBox.innerHTML = `<div class="wx-now">
        <p class="eyebrow">${place}${cell}</p>
        <p class="wx-big"><strong>${show(variable, main[at])}</strong><span>${when(series[at].time)}</span></p>
        <p class="wx-compare">${p.coverage.ia ? `<span class="model-seal">Modelo · 3 km</span> GFS a la misma hora: <b>${show(variable, gfs[at])}</b>`
          : 'Fuera de la zona de 3 km del modelo: solo GFS.'}</p>
        ${e ? `<dl class="wx-range"><div><dt>Mínima en ${series.length} h</dt><dd>${show(variable, main[e.min])}</dd><dd class="metric-note">${when(series[e.min].time)}</dd></div>
          <div><dt>Máxima en ${series.length} h</dt><dd>${show(variable, main[e.max])}</dd><dd class="metric-note">${when(series[e.max].time)}</dd></div></dl>` : ''}
      </div>
      <p class="wx-keys"><span class="k-ia">Modelo BurrosMX · 3 km</span><span class="k-gfs">GFS · 27 km</span></p>
      <div class="wx-chart" data-chart>${chart(series, variable, at)}</div>
      <p class="small-note">Desliza sobre la gráfica para mover la hora del mapa. ${v.label} de la celda, no una medición en tu punto exacto.</p>
      <details class="wx-table"><summary>Ver tabla cada 3 h</summary><div class="compare-scroll" tabindex="0" role="region" aria-label="Tabla del pronóstico">
        <table><thead><tr><th scope="col">Hora (Perú)</th><th scope="col">Modelo</th><th scope="col">GFS</th></tr></thead>
        <tbody>${rows.map(s => `<tr><th scope="row">${when(s.time)}</th>${['ia', 'gfs'].map(k => `<td>${show(variable, s[k]?.[variable] == null ? null : s[k][variable] * v.factor)}</td>`).join('')}</tr>`).join('')}</tbody></table>
      </div></details>`
  }

  async function setPoint(next, chip) {
    point = next
    data = undefined
    setPressed('.wx-point [aria-pressed]', chip)
    marker?.remove()
    marker = L.circleMarker([next.lat, next.lon], { radius: 8, weight: 3, color: '#fff', fillColor: '#103d32', fillOpacity: 1, interactive: false }).addTo(map)
    renderPoint()
    pointRequest?.abort()
    const request = pointRequest = new AbortController()
    try {
      const result = await pointSeries({ latitude: next.lat, longitude: next.lon }, HOURS, fetch, request.signal)
      if (request.signal.aborted || signal.aborted) return
      if (!result.points[0].coverage.gfs) throw new Error('Ese lugar está fuera de la zona del pronóstico.')
      data = result
    } catch (error) {
      if (request.signal.aborted || signal.aborted) return
      point.error = error instanceof TypeError ? offlineMessage() : error.message
    }
    renderPoint()
  }

  // Día en botones y hora (0–23 h de Perú) en el deslizador; las flechas avanzan de hora en hora y cruzan de día.
  function renderDays() {
    const label = (date, k) => k === 0 ? 'Hoy' : k === 1 ? 'Mañana' : day.format(new Date(`${date}T12:00:00-05:00`)).replace(/,|\.? \w+\.?$/g, '')
    $('.wx-days').innerHTML = daysOf(times).map((date, k) =>
      `<button type="button" data-day="${date}" aria-pressed="false" aria-label="${day.format(new Date(`${date}T12:00:00-05:00`))}">${label(date, k)}</button>`).join('')
  }

  function setIndex(next, fetchNow = true) {
    index = Math.min(times.length - 1, Math.max(0, next))
    const p = peru(times[index])
    slider.value = p.hour
    root.querySelectorAll('[data-day]').forEach(chip => chip.setAttribute('aria-pressed', String(chip.dataset.day === p.date)))
    if (fetchNow) load()
    else { showWhen(); renderPoint() }
  }

  // Arrastrar sobre la gráfica mueve la hora; al soltar se pide el mapa de esa hora.
  let dragging = false
  const fromPointer = event => {
    const box = pointBox.querySelector('[data-chart] svg')?.getBoundingClientRect()
    if (!box || !data) return
    const at = indexAt((event.clientX - box.left) / box.width * W, data.points[0].series.length)
    const t = data.points[0].series[at].time, k = times.indexOf(t)
    if (k >= 0 && k !== index) setIndex(k, false)
  }
  pointBox.addEventListener('pointerdown', event => {
    if (!event.target.closest('[data-chart]')) return
    dragging = true
    event.target.closest('[data-chart]').setPointerCapture(event.pointerId)
    fromPointer(event)
  })
  pointBox.addEventListener('pointermove', event => { if (dragging) fromPointer(event) })
  const release = () => { if (dragging) { dragging = false; load() } }
  pointBox.addEventListener('pointerup', release)
  pointBox.addEventListener('pointercancel', release)

  root.addEventListener('click', event => {
    const button = event.target.closest('button')
    if (!button) return
    if (button.dataset.var) {
      variable = button.dataset.var
      setPressed('[data-var]', button)
      load()
    } else if (button.dataset.source) {
      source = button.dataset.source
      setPressed('[data-source]', button)
      const pair = cache.get(`${variable}|${times[index]}`)
      if (pair) draw(pair)
      else load()
    } else if (button.dataset.step) setIndex(index + Number(button.dataset.step))
    else if (button.dataset.day) setIndex(timeIndex(times, button.dataset.day, Number(slider.value)))
    else if (button.dataset.place) {
      const place = places[Number(button.dataset.place)]
      setPoint({ lat: place.lat, lon: place.lon, name: place.name }, button)
      map.setView([place.lat, place.lon], Math.max(map.getZoom(), 10))
    } else if ('here' in button.dataset) {
      button.disabled = true
      navigator.geolocation.getCurrentPosition(position => {
        button.disabled = false
        const here = { lat: position.coords.latitude, lon: position.coords.longitude, name: 'Tu ubicación' }
        setPoint(here, button)
        map.setView([here.lat, here.lon], Math.max(map.getZoom(), 10))
      }, () => {
        button.disabled = false
        pointBox.innerHTML = '<p class="weather-status">No se pudo obtener tu ubicación. Revisa el permiso de ubicación o toca el mapa.</p>'
      }, { timeout: 15_000, maximumAge: 300_000 })
    }
  })
  slider.addEventListener('input', () => setIndex(timeIndex(times, peru(times[index]).date, Number(slider.value)), false))
  slider.addEventListener('change', () => load())
  map.on('click', event => setPoint({ lat: event.latlng.lat, lon: event.latlng.lng, name: null }))

  signal.addEventListener('abort', () => { gridRequest?.abort(); pointRequest?.abort() }, { once: true })
  status.textContent = 'Consultando el servidor…'
  fetch(apiUrl('api/meteo/status'), { signal }).then(response => response.json()).then(result => {
    if (signal.aborted) return
    info = result
    const last = info.live?.last_time
    // Hasta la última hora del GFS guardado; si ya venció, el servidor descarga uno nuevo al pedir el mapa.
    const all = hoursFrom(Date.now(), HOURS), fresh = all.filter(t => !last || t <= last)
    times = fresh.length ? fresh : all
    slider.disabled = !times.length
    renderDays()
    setIndex(0)
  }).catch(() => {
    if (!signal.aborted) status.textContent = offlineMessage()
  })
  return map
}
