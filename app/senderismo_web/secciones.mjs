import { compareRoutes, gfsContrast, TIE_EXPOSURE, variantVerdict } from './plan.mjs'

const n = new Intl.NumberFormat('es-PE', { maximumFractionDigits: 1 })
const fullDay = new Intl.DateTimeFormat('es-PE', {
  weekday: 'long', day: 'numeric', month: 'long', timeZone: 'America/Lima'
})
const limaDate = new Intl.DateTimeFormat('es-PE', {
  year: 'numeric', month: '2-digit', day: '2-digit', timeZone: 'America/Lima'
})
const clock = new Intl.DateTimeFormat('es-PE', {
  hour: '2-digit', minute: '2-digit', timeZone: 'America/Lima', hourCycle: 'h23'
})
const dateLabel = date => fullDay.format(new Date(`${date}T12:00:00-05:00`))
const timeLabel = hour => hour.slice(11, 16)
const difference = (best, worst, key) => Math.abs(best[key] - worst[key])
const limaToday = () => {
  const parts = Object.fromEntries(limaDate.formatToParts(new Date()).map(({ type, value }) => [type, value]))
  return `${parts.year}-${parts.month}-${parts.day}`
}
const runLabel = new Intl.DateTimeFormat('es-PE', {
  day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'America/Lima'
})
const shortDate = new Intl.DateTimeFormat('es-PE', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'America/Lima' })
const elapsed = minutes => `${Math.floor(minutes / 60)} h${minutes % 60 ? ` ${minutes % 60} min` : ''}`


export async function fetchForecast(id, mode, signal) {
  const response = await fetch(
    `api/pronostico/${id}?modo=${mode}`,
    { signal }
  )

  const contentType =
    response.headers.get('content-type') || ''

  if (!contentType.includes('application/json')) {
    throw new Error(
      'El servicio meteorológico no está disponible. ' +
      'Comprueba la conexión con el servidor de pronósticos.'
    )
  }

  const data = await response.json()

  if (!response.ok) {
    throw new Error(
      data.error || 'No se pudo consultar el pronóstico.'
    )
  }

  return data
}


// De dónde salen los datos de esta respuesta: corrida GFS en vivo o GFS oficial del reto → modelo de 3 km.
export async function showChain(status, meta, signal) {
  let source = `GFS oficial del hackathon · ${Number(meta.horas[0].slice(8, 10))}–${shortDate.format(new Date(meta.horas.at(-1)))}`
  if (meta.modo === 'vivo') {
    const run = await fetch('api/meteo/status', { signal })
      .then(response => response.json()).then(data => data.live?.gfs_run_initialisation?.ncep_gfs025).catch(() => null)
    source = run ? `GFS NOAA del ${runLabel.format(new Date(run))}` : 'GFS NOAA'
  }
  if (signal?.aborted) return
  status.parentElement.querySelector('.data-chain')?.remove()
  const chain = document.createElement('p')
  chain.className = 'data-chain'
  chain.innerHTML = `${meta.modo === 'vivo' ? '<span class="chain-live">En vivo</span>' : ''}<span>${source}</span>
    <span aria-hidden="true">→</span><span class="chain-model">Modelo BurrosMX ${meta.modeloId} · 3 km</span>`
  status.before(chain)
}

export const sourceField = id => `<fieldset class="mode-selector">
  <legend>Fuente del pronóstico</legend>
  <label><input type="radio" name="${id}" value="vivo" checked> En vivo</label>
  <label><input type="radio" name="${id}" value="historico"> Histórico · 15 jul 2024</label>
</fieldset>`

export const optionsFor = (routes, selected) => routes.map(route =>
  `<option value="${route.id}"${route.id === selected ? ' selected' : ''}>${route.name}</option>`
).join('')

export const heading = (title, copy, eyebrow) => `<header class="section-title">
  ${eyebrow ? `<p class="eyebrow">${eyebrow}</p>` : ''}<h1 id="page-title" tabindex="-1">${title}</h1>${copy ? `<p>${copy}</p>` : ''}
</header>`

function why(best, worst) {
  const parts = []
  const cold = difference(best, worst, 'cold')
  const wind = difference(best, worst, 'wind')
  if (cold >= .1) parts.push(`la mínima es ${n.format(cold)} °C más ${worst.cold < best.cold ? 'baja' : 'alta'}`)
  if (wind >= .1) parts.push(`el viento máximo es ${n.format(wind)} km/h ${worst.wind > best.wind ? 'mayor' : 'menor'}`)
  if (worst.route.minutes > best.route.minutes) parts.push(`la caminata dura ${worst.route.minutes - best.route.minutes} min más`)
  return parts.length ? `En la otra opción, ${parts.join(' y ')}.` :
    'Ambas opciones tienen condiciones similares a la resolución del modelo.'
}

// Variantes de un mismo destino: el modelo solo justifica elegir si pasan por celdas distintas y la diferencia es real.
function verdictText(v, best, worst, advice) {
  const name = item => `«${item.route.wayName}»`
  const points = n.format(Math.abs(v.diff))
  const cells = count => `${count} ${count === 1 ? 'celda' : 'celdas'} de 3 km`
  if (v.same) {
    return `<b>El modelo no distingue estos trazados.</b> Los dos cruzan las mismas ${cells(v.shared.length)}, así que ven el mismo frío y viento; la diferencia de ${points} puntos sale de cuánto tarda cada uno. ${advice}`
  }
  const extra = v.onlyWorst.length ? `${name(worst)} cruza ${cells(v.onlyWorst.length)} que ${name(best)} no toca`
    : `${name(best)} cruza ${cells(v.onlyBest.length)} que ${name(worst)} no toca`
  if (v.tie) return `<b>Empate.</b> ${extra}, pero la diferencia es de ${points} puntos, menos de ${n.format(TIE_EXPOSURE)}: medio grado o 2.5 km/h. ${advice}`
  return `<b>Conviene ${name(best)}.</b> ${extra}. ${why(best, worst)} Son ${points} puntos menos de exposición.`
}

function rankCard(item, label, cls, scoped) {
  return `<article class="rank-card ${cls}">
    <p class="eyebrow">${label}</p>
    <h3>${scoped ? item.route.wayName : item.route.name}</h3>
    <p class="rank-time"><strong>${timeLabel(item.hour)}–${clock.format(item.end)}</strong> · ${elapsed(item.route.minutes)} · ${n.format(item.route.profile.at(-1)[3] / 1000)} km de ida</p>
    <dl class="weather-metrics">
      <div><dt>Temperatura mínima</dt><dd>${n.format(item.cold)} °C</dd></div>
      <div><dt>Viento máximo</dt><dd>${n.format(item.wind)} km/h</dd></div>
    </dl>
    ${scoped ? `<p class="small-note">${item.route.wayNote}</p>` : ''}
    <a class="card-link" href="#planificador/${item.route.id}">Abrir en el planificador <span aria-hidden="true">→</span></a>
  </article>`
}

// «Lo que GFS no ve»: qué elegiría el GFS de 27 km sin el modelo y cuánto cambia esa salida a 3 km.
function contrastCard(c, scoped) {
  const name = item => scoped ? item.route.wayName : item.route.name
  const degrees = value => `${n.format(value)} °C`
  if (c.sameHour) {
    return `<section class="model-contrast model-contrast-same" aria-label="Comparación con GFS">
      <p class="eyebrow">Modelo 3 km y GFS 27 km</p>
      <h3>Coinciden: ${name(c.best)} a las ${timeLabel(c.best.hour)}</h3>
    </section>`
  }
  const windDelta = c.wind.model - c.wind.gfs
  const title = c.sameRoute
    ? `Con solo GFS saldrías a las ${timeLabel(c.pick.hour)}`
    : `Con solo GFS irías a ${name(c.pick)}`
  const verdict = c.sameRoute
    ? `El modelo recomienda salir a las ${timeLabel(c.best.hour)}.`
    : `El modelo lo deja ${c.rank}.º de ${c.total}.`
  return `<section class="model-contrast" aria-label="Comparación con GFS">
    <p class="eyebrow">Lo que GFS no ve</p>
    <h3>${title}</h3>
    <dl class="contrast-values">
      <div><dt>GFS · 27 km</dt><dd>${degrees(c.cold.gfs)}</dd></div>
      <div><dt>Modelo · 3 km</dt><dd>${degrees(c.cold.model)}</dd></div>
    </dl>
    <p>Temperatura mínima del recorrido saliendo a las ${timeLabel(c.pick.hour)}${Math.abs(windDelta) >= 5 ? `. Viento máximo: ${n.format(c.wind.model)} km/h según el modelo, ${n.format(c.wind.gfs)} km/h según GFS` : ''}. ${verdict}</p>
    <details><summary>¿Por qué difieren?</summary><p>Una celda de GFS mide unos 27 km y mezcla valles y cumbres. El modelo BurrosMX aprendió de las simulaciones WRF a 3 km y del relieve que entregó el hackathon, así que distingue la altura y la forma de cada tramo.</p></details>
  </section>`
}

export function mountRanking(root, candidates, signal, scoped = false, advice = '') {
  const source = root.querySelector('fieldset')
  const status = root.querySelector('[role=status]')
  const content = root.querySelector('[data-ranking]')
  const today = limaToday()
  let load = 0
  let current
  let data = []
  let mode

  function render() {
    const dateInput = content.querySelector('select')
    if (dateInput) current = dateInput.value
    const result = content.querySelector('.rank-result')
    const { ranked, unavailable } = compareRoutes(data, current)
    const contrast = gfsContrast(data, current)
    const [best] = ranked
    const worst = ranked.length > 1 ? ranked.at(-1) : null
    const verdict = scoped && worst ? variantVerdict(best, worst, Object.fromEntries(data.map(entry => [entry.route.id, entry.data.celdas]))) : null
    const sameWeather = worst && (verdict ? verdict.tie : Math.abs(worst.exposure - best.exposure) < .01)
    const day = current === today && mode === 'vivo' ? 'hoy' : dateLabel(current)
    const next = dateInput?.options[dateInput.selectedIndex + 1]
    result.innerHTML = `<p class="ranking-date">${scoped ? 'Variantes hacia el mismo destino' : 'Destinos distintos en Áncash'} · ${day}</p>
      ${best ? `<div class="rank-grid">${rankCard(best, sameWeather ? 'Exposición similar' : worst ? 'Mejor caso' : 'Única opción disponible', 'rank-best', scoped)}
      ${worst ? rankCard(worst, sameWeather ? 'Exposición similar' : 'Peor caso', 'rank-worst', scoped) : ''}</div>` :
        '<p class="rank-empty">No hay salidas futuras que permitan completar la ida y la vuelta en la ventana de comparación.</p>'}
      ${contrast && !(verdict?.tie && !contrast.sameRoute) ? contrastCard(contrast, scoped) : ''}
      ${verdict ? `<p class="rank-why">${verdictText(verdict, best, worst, advice)}</p>`
        : worst ? `<p class="rank-why"><b>Por qué cambia la elección.</b> ${why(best, worst)}</p>` : ''}
      ${unavailable.length ? `<details class="no-windows"><summary>${unavailable.length} ${unavailable.length === 1 ? 'opción sin horario' : 'opciones sin horario'}</summary>
        <ul>${unavailable.map(route => `<li>${scoped ? route.wayName : route.name} · necesita ${elapsed(route.minutes)} para ida y vuelta.</li>`).join('')}</ul></details>` : ''}
      ${!worst && current === today && next ? '<button class="button secondary next-day">Ver horarios de mañana</button>' : ''}
      <details class="small-note rank-method"><summary>¿Cómo se compara?</summary><p>Cada opción se compara en su mejor horario disponible. Se pide partir desde las 06:00 y terminar hasta las 17:00, hora de Perú. El índice suma los grados por debajo de 8 °C y el viento máximo dividido entre 5. La lluvia, los rayos y las ráfagas quedan fuera del modelo.${scoped ? ` Entre trazados del mismo destino, uno solo se declara mejor si cruza celdas de 3 km distintas y la diferencia llega a ${n.format(TIE_EXPOSURE)} puntos.` : ''}</p></details>`
    result.querySelector('.next-day')?.addEventListener('click', () => {
      dateInput.value = next.value
      render()
      dateInput.focus()
    })
  }

  async function refresh() {
    const id = ++load
    mode = source.querySelector(':checked').value
    status.textContent = 'Calculando condiciones con el modelo BurrosMX…'
    root.querySelector('.data-chain')?.remove()
    content.replaceChildren()
    const answers = await Promise.allSettled(candidates.map(async route => ({
      route, data: await fetchForecast(route.id, mode, signal)
    })))
    if (signal.aborted || id !== load) return
    data = answers.filter(answer => answer.status === 'fulfilled').map(answer => answer.value)
    if (!data.length) {
      status.textContent = navigator.onLine
        ? answers[0]?.reason?.message || 'El pronóstico no está disponible.'
        : 'Estás sin conexión. Puedes seguir explorando los mapas.'
      return
    }
    const availableDates = [...new Set(data[0].data.meta.horas.map(value => value.slice(0, 10)))]
    if (mode === 'vivo' && !availableDates.includes(today)) availableDates.unshift(today)
    // Si hoy ya no da tiempo de ida y vuelta, se abre el primer día con salidas.
    current = availableDates.find(date => (mode === 'historico' || date >= today) && compareRoutes(data, date).ranked.length)
      ?? (mode === 'vivo' ? today : availableDates[0])
    const notice = data.find(entry => entry.data.meta.aviso)?.data.meta.aviso
    status.textContent = [
      mode === 'historico' ? 'Ejemplo de julio de 2024.' : notice,
      mode === 'vivo' && current !== today ? 'Hoy ya no da tiempo de ir y volver antes de las 17:00; te mostramos el día siguiente.' : '',
      data.length < answers.length ? `Datos disponibles para ${data.length} de ${answers.length} opciones.` : ''
    ].filter(Boolean).join(' ')
    showChain(status, data[0].data.meta, signal)
    content.innerHTML = `<label class="field" for="${root.id}-dia">Día de salida
      <select id="${root.id}-dia">${availableDates.map(date => `<option value="${date}"${date === current ? ' selected' : ''}>${date === today ? 'Hoy · ' : ''}${dateLabel(date)}</option>`).join('')}</select></label>
      <div class="rank-result" aria-live="polite"></div>`
    content.querySelector('select').addEventListener('change', render)
    render()
  }

  source.addEventListener('change', refresh)
  refresh()
}

const variables = {
  temperature: { label: 'Temperatura', unit: '°C', value: values => values[0] },
  humidity: { label: 'Humedad relativa', unit: '%', value: values => values[1] },
  wind: { label: 'Viento a 10 m', unit: 'km/h', value: values => Math.hypot(values[2], values[3]) * 3.6 },
  u: { label: 'Viento este-oeste (U)', unit: 'm/s', value: values => values[2] },
  v: { label: 'Viento norte-sur (V)', unit: 'm/s', value: values => values[3] },
}

function modelChart(data, index, variable) {
  const lines = ['gfs', 'ia'].map(key => data[key].map(row => variable.value(row[index])))
  const flat = lines.flat()
  const low = Math.floor(Math.min(...flat)), high = Math.ceil(Math.max(...flat)) + .01
  const points = values => values.map((v, i) =>
    `${i * 100 / Math.max(1, values.length - 1)},${37 - (v - low) * 34 / (high - low)}`).join(' ')
  return `<div class="chart meteo-chart"><div class="chart-axis"><span>${n.format(high)} ${variable.unit}</span>
    <span>${n.format(low)} ${variable.unit}</span></div>
    <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true">
      <path d="M0 5H100M0 20H100M0 37H100" stroke="#d0ded0" stroke-width=".3"/>
      <polyline points="${points(lines[0])}" fill="none" stroke="#86511d" stroke-width="2" vector-effect="non-scaling-stroke"/>
      <polyline points="${points(lines[1])}" fill="none" stroke="#17644a" stroke-width="2" vector-effect="non-scaling-stroke"/>
    </svg></div><p class="small-note">72 h · verde: modelo · ocre: GFS</p>`
}

export function mountExplorer(root, route, signal, mapValues, compare) {
  const modeField = root.querySelector('fieldset')
  const status = root.querySelector('[role=status]')
  const result = root.querySelector('[data-explorer]')
  let generation = 0
  let timer
  const stop = () => {
    clearInterval(timer)
    timer = undefined
    const button = result.querySelector('.timeline-play')
    if (button) button.textContent = 'Reproducir'
    result.querySelector('.readings')?.setAttribute('aria-live', 'polite')
  }
  signal.addEventListener('abort', stop, { once: true })

  async function refresh() {
    const id = ++generation
    const mode = modeField.querySelector(':checked').value
    stop()
    status.textContent = 'Consultando 72 horas del modelo BurrosMX…'
    root.querySelector('.data-chain')?.remove()
    result.replaceChildren()
    try {
      const data = await fetchForecast(route.id, mode, signal)
      if (signal.aborted || id !== generation) return
      status.textContent = data.meta.aviso || ''
      showChain(status, data.meta, signal)
      result.innerHTML = `<div class="readings" aria-live="polite"></div><div class="meteo-plot"></div><div class="schedule-controls">
        <label for="variable">Variable<select id="variable">${Object.entries(variables).map(([key, item]) => `<option value="${key}">${item.label}</option>`).join('')}</select></label>
        <label for="meteo-hora">Hora en Perú<select id="meteo-hora">${data.meta.horas.map((hour, i) => `<option value="${i}">${hour.slice(8, 10)}/${hour.slice(5, 7)} · ${timeLabel(hour)}</option>`).join('')}</select></label>
        <label for="meteo-punto">Punto del sendero<select id="meteo-punto">${data.puntos.map((point, i) => `<option value="${i}">${n.format(point[3] / 1000)} km · ${n.format(point[2])} m</option>`).join('')}</select></label>
        </div><div class="timeline">
          <button class="button secondary timeline-play">Reproducir</button>
          <div><label for="meteo-range">Línea de tiempo</label><input type="range" id="meteo-range" min="0" max="${data.meta.horas.length - 1}" value="0"></div>
        </div>`
      const hour = result.querySelector('#meteo-hora')
      const point = result.querySelector('#meteo-punto')
      const range = result.querySelector('#meteo-range')
      const play = result.querySelector('.timeline-play')
      function show() {
        const variable = variables[result.querySelector('#variable').value]
        const i = Number(hour.value)
        const j = Number(point.value)
        range.value = hour.value
        range.setAttribute('aria-valuetext', hour.options[i].textContent)
        const value = key => `${n.format(variable.value(data[key][i][j]))} ${variable.unit}`
        result.querySelector('.readings').innerHTML = `<dl class="weather-metrics forecast-card">
          <div><dt>Modelo BurrosMX · 3 km</dt><dd>${value('ia')}</dd></div>
          <div><dt>GFS · 27 km</dt><dd>${value('gfs')}</dd></div>
          <div><dt>Altitud del terreno</dt><dd>${n.format(data.puntos[j][2])} m</dd></div></dl>`
        result.querySelector('.meteo-plot').innerHTML = compare ? modelChart(data, j, variable) : ''
        if (mapValues) {
          mapValues(data.puntos.map(([lon, lat], k) => ({
            lon, lat, value: variable.value(data.ia[i][k]), coarse: variable.value(data.gfs[i][k]), unit: variable.unit
          })), j, index => {
            stop()
            point.value = index
            show()
          })
        }
      }
      result.querySelector('.schedule-controls').addEventListener('change', () => {
        stop()
        show()
      })
      range.addEventListener('input', () => {
        stop()
        hour.value = range.value
        show()
      })
      play.addEventListener('click', () => {
        if (timer) {
          stop()
          return
        }
        if (hour.selectedIndex === data.meta.horas.length - 1) hour.selectedIndex = 0
        play.textContent = 'Pausar'
        result.querySelector('.readings').setAttribute('aria-live', 'off')
        show()
        timer = setInterval(() => {
          if (hour.selectedIndex < data.meta.horas.length - 1) hour.selectedIndex++
          show()
          if (hour.selectedIndex === data.meta.horas.length - 1) stop()
        }, 850)
      })
      show()
    } catch (error) {
      if (signal.aborted || id !== generation) return
      status.textContent = navigator.onLine ? error.message : 'Estás sin conexión. El relieve sigue disponible.'
    }
  }
  modeField.addEventListener('change', refresh)
  refresh()
}

// Inicio: la mejor salida de hoy (o del próximo día con opciones) según el modelo, y qué elegiría solo GFS.
export async function mountTodayPick(root, candidates, signal) {
  root.innerHTML = '<p class="today-loading" role="status">Calculando la mejor salida de hoy con el modelo BurrosMX…</p>'
  const answers = await Promise.allSettled(candidates.map(async route => ({
    route, data: await fetchForecast(route.id, 'vivo', signal)
  })))
  if (signal.aborted) return
  const data = answers.filter(answer => answer.status === 'fulfilled').map(answer => answer.value)
  const dates = data.length ? [...new Set(data[0].data.meta.horas.map(hour => hour.slice(0, 10)))] : []
  const date = dates.find(day => compareRoutes(data, day).ranked.length)
  // Sin servidor o sin conexión el inicio queda como antes.
  if (!date) return root.remove()
  const [best] = compareRoutes(data, date).ranked
  const c = gfsContrast(data, date)
  root.innerHTML = `<p class="eyebrow">La mejor salida · ${date === limaToday() ? 'hoy' : dateLabel(date)}</p>
    <h2>${best.route.name} a las ${timeLabel(best.hour)}</h2>
    <p class="today-values"><span>Mínima ${n.format(best.cold)} °C</span><span>Viento ${n.format(best.wind)} km/h</span><span class="model-seal">Modelo BurrosMX · 3 km</span></p>
    ${c && !c.sameRoute ? `<p class="today-gfs">Con solo GFS irías a ${c.pick.route.name}: GFS calcula ${n.format(c.cold.gfs)} °C y el modelo, ${n.format(c.cold.model)} °C.</p>` : ''}
    <a class="button primary" href="#planificador/${best.route.id}">Planear esta salida <span aria-hidden="true">→</span></a>`
}

// Página del modelo: temperatura a lo largo de un sendero según GFS y según el modelo, con el relieve de fondo.
export async function mountModelEvidence(root, route, signal) {
  root.innerHTML = '<p class="today-loading" role="status">Consultando el modelo…</p>'
  let data
  try {
    data = await fetchForecast(route.id, 'vivo', signal)
  } catch {
    if (!signal.aborted) root.innerHTML = '<p class="small-note">El gráfico necesita el servidor de pronóstico.</p>'
    return
  }
  if (signal.aborted) return
  const index = Math.max(0, data.meta.horas.findIndex(hour => hour.endsWith('T08:00-05:00')))
  const points = data.puntos.map(([, , altitude, distance], k) => ({
    distance, altitude, ia: data.ia[index][k][0], gfs: data.gfs[index][k][0]
  }))
  const temps = points.flatMap(p => [p.ia, p.gfs])
  const low = Math.floor(Math.min(...temps)) - 1, high = Math.ceil(Math.max(...temps)) + 1
  const alts = points.map(p => p.altitude)
  const top = Math.max(...alts), bottom = Math.min(...alts)
  const length = points.at(-1).distance || 1
  const x = p => 40 + p.distance / length * 270
  const y = value => 150 - (value - low) / (high - low) * 130
  const line = key => points.map(p => `${x(p).toFixed(1)},${y(p[key]).toFixed(1)}`).join(' ')
  const relief = `40,150 ${points.map(p => `${x(p).toFixed(1)},${(150 - (p.altitude - bottom) / (top - bottom || 1) * 70).toFixed(1)}`).join(' ')} 310,150`
  const summit = points.reduce((a, b) => b.altitude > a.altitude ? b : a)
  root.innerHTML = `<figure class="evidence-chart">
    <svg viewBox="0 0 320 170" role="img" aria-label="Temperatura a lo largo de ${route.name}: el modelo estima ${n.format(summit.ia)} °C en el punto más alto y GFS ${n.format(summit.gfs)} °C.">
      <polygon points="${relief}" fill="#eaf0e5"/>
      <path d="M40 20H310M40 85H310M40 150H310" stroke="#dce1d6" stroke-width="1"/>
      <text x="34" y="24" text-anchor="end">${high} °C</text><text x="34" y="154" text-anchor="end">${low} °C</text>
      <polyline points="${line('gfs')}" fill="none" stroke="#86511d" stroke-width="2.5" stroke-dasharray="6 4"/>
      <polyline points="${line('ia')}" fill="none" stroke="#175343" stroke-width="3"/>
      <text x="40" y="166">0 km</text><text x="310" y="166" text-anchor="end">${n.format(length / 1000)} km</text>
    </svg>
    <figcaption><span class="key key-ia">Modelo · 3 km</span><span class="key key-gfs">GFS · 27 km</span><span class="key key-relief">Relieve ${n.format(bottom)}–${n.format(top)} m</span></figcaption>
  </figure>
  <p>${route.name}, ${dateLabel(data.meta.horas[index].slice(0, 10))} a las ${timeLabel(data.meta.horas[index])}. En el punto más alto (${n.format(summit.altitude)} m) el modelo estima <strong>${n.format(summit.ia)} °C</strong> y GFS <strong>${n.format(summit.gfs)} °C</strong>.</p>`
  showChain(root.querySelector('figure'), data.meta, signal)
}
