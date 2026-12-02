import { compareRoutes } from './plan.mjs'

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


export const sourceField = id => `<fieldset class="mode-selector">
  <legend>Fuente del pronóstico</legend>
  <label><input type="radio" name="${id}" value="vivo" checked> En vivo</label>
  <label><input type="radio" name="${id}" value="historico"> Histórico · 15 jul 2024</label>
</fieldset>`

export const optionsFor = (routes, selected) => routes.map(route =>
  `<option value="${route.id}"${route.id === selected ? ' selected' : ''}>${route.name}</option>`
).join('')

export const heading = (title, copy, eyebrow) => `<header class="section-title">
  <p class="eyebrow">${eyebrow}</p><h1 id="page-title" tabindex="-1">${title}</h1><p>${copy}</p>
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

function rankCard(item, label, cls, scoped) {
  return `<article class="rank-card ${cls}">
    <p class="eyebrow">${label}</p>
    <h3>${scoped ? item.route.wayName : item.route.name}</h3>
    <p class="rank-time"><strong>${timeLabel(item.hour)}–${clock.format(item.end)}</strong> · ${elapsed(item.route.minutes)} · ${n.format(item.route.distance)} km</p>
    <dl class="weather-metrics">
      <div><dt>Temperatura mínima</dt><dd>${n.format(item.cold)} °C</dd></div>
      <div><dt>Viento máximo</dt><dd>${n.format(item.wind)} km/h</dd></div>
    </dl>
    ${scoped ? `<p class="small-note">${item.route.wayNote}</p>` : ''}
    <a class="card-link" href="#planificador/${item.route.id}">Abrir en el planificador <span aria-hidden="true">→</span></a>
  </article>`
}

export function mountRanking(root, candidates, signal, scoped = false) {
  const source = root.querySelector('fieldset')
  const status = root.querySelector('[role=status]')
  const content = root.querySelector('[data-ranking]')
  const parts = Object.fromEntries(limaDate.formatToParts(new Date()).map(({ type, value }) => [type, value]))
  const today = `${parts.year}-${parts.month}-${parts.day}`
  let load = 0
  let current
  let data = []
  let mode

  function render() {
    const dateInput = content.querySelector('select')
    if (dateInput) current = dateInput.value
    const result = content.querySelector('.rank-result')
    const { ranked, unavailable } = compareRoutes(data, current)
    const [best] = ranked
    const worst = ranked.length > 1 ? ranked.at(-1) : null
    const sameWeather = worst && Math.abs(worst.exposure - best.exposure) < .01
    const day = current === today && mode === 'vivo' ? 'hoy' : dateLabel(current)
    const next = dateInput?.options[dateInput.selectedIndex + 1]
    result.innerHTML = `<p class="ranking-date">${scoped ? 'Variantes hacia el mismo destino' : 'Destinos distintos en Áncash'} · ${day}</p>
      ${best ? `<div class="rank-grid">${rankCard(best, worst ? 'Mejor caso' : 'Única opción disponible', 'rank-best', scoped)}
      ${worst ? rankCard(worst, sameWeather ? 'Exposición similar' : 'Peor caso', 'rank-worst', scoped) : ''}</div>` :
        '<p class="rank-empty">No hay salidas futuras que permitan completar la ida y la vuelta en la ventana de comparación.</p>'}
      ${worst ? `<p class="rank-why"><b>Por qué cambia la elección.</b> ${why(best, worst)}</p>` : ''}
      ${unavailable.length ? `<details class="no-windows"><summary>${unavailable.length} ${unavailable.length === 1 ? 'opción sin horario' : 'opciones sin horario'}</summary>
        <ul>${unavailable.map(route => `<li>${scoped ? route.wayName : route.name} · necesita ${elapsed(route.minutes)} para ida y vuelta.</li>`).join('')}</ul></details>` : ''}
      ${!worst && current === today && next ? '<button class="button secondary next-day">Ver horarios de mañana</button>' : ''}
      <p class="small-note">Cada opción se compara en su mejor horario disponible. Se pide partir desde las 06:00 y terminar hasta las 17:00, hora de Perú. El índice suma los grados por debajo de 8 °C y el viento máximo dividido entre 5. La lluvia, los rayos y las ráfagas quedan fuera del modelo.</p>`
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
    current = mode === 'vivo' ? today : availableDates[0]
    const notice = data.find(entry => entry.data.meta.aviso)?.data.meta.aviso
    status.textContent = [
      mode === 'historico' ? 'Ejemplo de julio de 2024.' : notice || 'Pronóstico en vivo · hora de Perú.',
      data.length < answers.length ? `Datos disponibles para ${data.length} de ${answers.length} opciones.` : ''
    ].filter(Boolean).join(' ')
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
    </svg></div><p class="small-note">Serie de 72 h · verde IA · ocre GFS. Consulta el selector de hora para leer los valores exactos.</p>`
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
    result.replaceChildren()
    try {
      const data = await fetchForecast(route.id, mode, signal)
      if (signal.aborted || id !== generation) return
      status.textContent = data.meta.aviso || `${data.meta.fuente} · ${dateLabel(data.meta.horas[0].slice(0, 10))}`
      result.innerHTML = `<div class="schedule-controls">
        <label for="variable">Variable<select id="variable">${Object.entries(variables).map(([key, item]) => `<option value="${key}">${item.label}</option>`).join('')}</select></label>
        <label for="meteo-hora">Hora en Perú<select id="meteo-hora">${data.meta.horas.map((hour, i) => `<option value="${i}">${hour.slice(8, 10)}/${hour.slice(5, 7)} · ${timeLabel(hour)}</option>`).join('')}</select></label>
        <label for="meteo-punto">Punto del sendero<select id="meteo-punto">${data.puntos.map((point, i) => `<option value="${i}">${n.format(point[3] / 1000)} km · ${n.format(point[2])} m</option>`).join('')}</select></label>
        </div><div class="timeline">
          <button class="button secondary timeline-play">Reproducir</button>
          <div><label for="meteo-range">Línea de tiempo</label><input type="range" id="meteo-range" min="0" max="${data.meta.horas.length - 1}" value="0"></div>
        </div><div class="readings" aria-live="polite"></div><div class="meteo-plot"></div>`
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
          <div><dt>BurrosMX IA · 3 km</dt><dd>${value('ia')}</dd></div>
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
