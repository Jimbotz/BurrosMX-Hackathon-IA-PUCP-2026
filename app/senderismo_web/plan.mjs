// Condiciones interpoladas entre horas de pronóstico y puntos muestreados del sendero.
function sample(data, field, time, index) {
  const hour = (time - Date.parse(data.meta.horas[0])) / 3_600_000
  const from = Math.floor(hour)
  const fraction = hour - from
  const a = data[field][from][index]
  const b = data[field][Math.ceil(hour)][index]
  const [temp, humidity, u, v] = a.map((value, c) => value + fraction * (b[c] - value))
  return { temp, humidity, wind: Math.hypot(u, v) * 3.6, u, v }
}

// field: 'ia' (modelo de 3 km, lo que usa la app) o 'gfs' (27 km), para comparar qué decidiría cada fuente.
export function compareDepartures(data, minutes, date, now = Date.now(), field = 'ia') {
  const first = Date.parse(data.meta.horas[0])
  const last = Date.parse(data.meta.horas.at(-1))
  return data.meta.horas.filter(hour => {
    const time = Date.parse(hour)
    const local = Number(hour.slice(11, 13))
    return hour.startsWith(date) && local >= 6 && local * 60 + minutes <= 17 * 60 &&
      time >= first && time + minutes * 60_000 <= last &&
      (data.meta.modo === 'historico' || time >= now)
  }).map(hour => {
    const departure = Date.parse(hour)
    const end = departure + minutes * 60_000
    const lastDistance = data.puntos.at(-1)[3]
    const checkpoints = data.puntos.map((point, index) => {
      const ratio = point[3] / lastDistance
      return { point, index, time: departure + ratio * (end - departure) * .55 }
    })
    const itinerary = checkpoints.concat(checkpoints.slice(0, -1).reverse().map(step => ({
      ...step, time: end - step.point[3] / lastDistance * (end - departure) * .45
    })))
    const steps = itinerary.map(step => ({
      ...step,
      ia: sample(data, 'ia', step.time, step.index),
      gfs: sample(data, 'gfs', step.time, step.index)
    }))
    const cold = Math.min(...steps.map(step => step[field].temp))
    const wind = Math.max(...steps.map(step => step[field].wind))
    return { hour, end, cold, wind, steps, exposure: Math.max(0, 8 - cold) + wind / 5 }
  })
}

export function compareRoutes(entries, date, now = Date.now(), field = 'ia') {
  const evaluated = entries.map(({ route, data }) => ({
    route, options: compareDepartures(data, route.minutes, date, now, field)
  }))
  const available = evaluated.filter(entry => entry.options.length)
  const byExposure = (a, b) => a.exposure - b.exposure
  const ranked = available.map(({ route, options }) => ({
    route, ...options.reduce((best, option) => byExposure(option, best) < 0 ? option : best)
  })).sort((a, b) => byExposure(a, b) || a.route.minutes - b.route.minutes)
  return { ranked, unavailable: evaluated.filter(entry => !entry.options.length).map(entry => entry.route) }
}

// Qué salida recomendaría solo el GFS de 27 km y cómo ve el modelo esa misma salida.
// null si no hay al menos dos opciones que comparar.
export function gfsContrast(entries, date, now = Date.now()) {
  const model = compareRoutes(entries, date, now).ranked
  const gfs = compareRoutes(entries, date, now, 'gfs').ranked
  if (model.length < 2 || !gfs.length) return null
  const [pick] = gfs
  const [best] = model
  return {
    pick, best,
    sameRoute: pick.route.id === best.route.id,
    sameHour: pick.route.id === best.route.id && pick.hour === best.hour,
    rank: model.findIndex(item => item.route.id === pick.route.id) + 1,
    total: model.length,
    cold: { gfs: pick.cold, model: Math.min(...pick.steps.map(step => step.ia.temp)) },
    wind: { gfs: pick.wind, model: Math.max(...pick.steps.map(step => step.ia.wind)) },
  }
}

// Diferencia mínima para declarar un trazado mejor que otro: 0.5 puntos = medio grado o 2.5 km/h de viento.
// ponytail: umbral fijo; por debajo, el modelo de 3 km no justifica la elección. Revisar con validación en campo.
export const TIE_EXPOSURE = .5

// ¿Justifica el modelo elegir una variante? best y worst salen de compareRoutes; cells: { [routeId]: [[fila, col], …] }.
// same: cruzan las mismas celdas de 3 km (el modelo ve el mismo clima y la diferencia viene solo del horario).
export function variantVerdict(best, worst, cells) {
  const set = id => new Set((cells[id] ?? []).map(cell => cell.join(',')))
  const a = set(best.route.id), b = set(worst.route.id)
  if (!a.size || !b.size) return null
  const onlyWorst = [...b].filter(cell => !a.has(cell)), onlyBest = [...a].filter(cell => !b.has(cell))
  const same = !onlyWorst.length && !onlyBest.length
  const diff = worst.exposure - best.exposure
  return { same, diff, tie: same || diff < TIE_EXPOSURE, onlyBest, onlyWorst, shared: [...a].filter(cell => b.has(cell)) }
}
