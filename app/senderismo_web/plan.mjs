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

export function compareDepartures(data, minutes, date, now = Date.now()) {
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
    const cold = Math.min(...steps.map(step => step.ia.temp))
    const wind = Math.max(...steps.map(step => step.ia.wind))
    return { hour, end, cold, wind, steps, exposure: Math.max(0, 8 - cold) + wind / 5 }
  })
}

export function compareRoutes(entries, date, now = Date.now()) {
  const evaluated = entries.map(({ route, data }) => ({
    route, options: compareDepartures(data, route.minutes, date, now)
  }))
  const available = evaluated.filter(entry => entry.options.length)
  const byExposure = (a, b) => a.exposure - b.exposure
  const ranked = available.map(({ route, options }) => ({
    route, ...options.reduce((best, option) => byExposure(option, best) < 0 ? option : best)
  })).sort((a, b) => byExposure(a, b) || a.route.minutes - b.route.minutes)
  return { ranked, unavailable: evaluated.filter(entry => !entry.options.length).map(entry => entry.route) }
}
