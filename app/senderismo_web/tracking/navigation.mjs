// Registro de la trayectoria real y comparación con la ruta planeada.
// Recibe posiciones con el formato de gps.mjs; las rutas son listas [lon, lat] como en rutas.json.
import { metres } from '../trazado.mjs'

// Valores preliminares, no son umbrales de seguridad validados.
export const NAV_DEFAULTS = {
  warnM: 50,           // advertencia por desviación
  alertM: 100,         // alerta por desviación
  confirmReadings: 3,  // lecturas consecutivas para confirmar un desvío
  clearReadings: 2,    // lecturas consecutivas de vuelta en la ruta para quitar el aviso
}

const METRES_PER_DEGREE = 12_742_017.6 * Math.PI / 360  // mismo radio terrestre que metres()
const radians = degrees => degrees * Math.PI / 180

// Punto de la ruta más cercano: { distance (m), index del segmento, t (0–1 dentro del segmento), point [lon, lat] }.
// Proyección plana local: basta a escala de sendero.
export function nearestOnTrack([lon, lat], track) {
  const kx = METRES_PER_DEGREE * Math.cos(radians(lat)), ky = METRES_PER_DEGREE
  const local = ([x, y]) => [(x - lon) * kx, (y - lat) * ky]
  let best = { distance: track.length ? Math.hypot(...local(track[0])) : Infinity, index: 0, t: 0, point: track[0] }
  for (let i = 1; i < track.length; i++) {
    const [ax, ay] = local(track[i - 1]), [bx, by] = local(track[i])
    const dx = bx - ax, dy = by - ay, length = dx * dx + dy * dy
    const t = length ? Math.max(0, Math.min(1, -(ax * dx + ay * dy) / length)) : 0
    const distance = Math.hypot(ax + t * dx, ay + t * dy)
    if (distance < best.distance) {
      const [a, b] = [track[i - 1], track[i]]
      best = { distance, index: i, t, point: [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])] }
    }
  }
  return best
}

export const distanceToTrack = (point, track) => nearestOnTrack(point, track).distance

// Rumbo inicial de a hacia b en grados (0 = norte, 90 = este).
export function bearing([lon1, lat1], [lon2, lat2]) {
  const dLon = radians(lon2 - lon1)
  const y = Math.sin(dLon) * Math.cos(radians(lat2))
  const x = Math.cos(radians(lat1)) * Math.sin(radians(lat2)) - Math.sin(radians(lat1)) * Math.cos(radians(lat2)) * Math.cos(dLon)
  return (Math.atan2(y, x) * 180 / Math.PI + 360) % 360
}

export const compass = degrees =>
  ['norte', 'noreste', 'este', 'sureste', 'sur', 'suroeste', 'oeste', 'noroeste'][Math.round(degrees / 45) % 8]

const pointOf = position => [position.longitude, position.latitude]

export function createNavigation({ route = null, ...overrides } = {}) {
  const options = { ...NAV_DEFAULTS, ...overrides }
  // Distancia acumulada hasta cada vértice, para saber cuánto de la ruta se ha recorrido.
  let cumulative, routeLengthM
  const measure = () => {
    cumulative = [0]
    for (let i = 1; i < (route?.length ?? 0); i++) cumulative.push(cumulative[i - 1] + metres(route[i - 1], route[i]))
    routeLengthM = route ? cumulative.at(-1) : null
  }
  measure()

  const segments = [[]]
  let distanceM = 0, elapsedS = 0, warnStreak = 0, alertStreak = 0, okStreak = 0
  let deviation = 'none', deviatedSince = null
  let status = {
    distanceM, elapsedS, offRouteM: null, deviation, deviatedSince,
    routeLengthM, alongM: null, remainingM: null, backToRoute: null,
  }

  const tracks = () => segments.filter(s => s.length > 1).map(s => s.map(pointOf))
  const startedAt = () => segments.flat()[0]?.recorded_at ?? null
  const endedAt = () => segments.flat().at(-1)?.recorded_at ?? null

  return {
    update(position) {
      const segment = segments.at(-1)
      const previous = segment.at(-1)
      // Ignora repetidas o fuera de orden, por ejemplo al reprocesar posiciones guardadas.
      if (previous && position.recorded_at <= previous.recorded_at) return status
      if (previous) {
        distanceM += metres(pointOf(previous), pointOf(position))
        elapsedS += (Date.parse(position.recorded_at) - Date.parse(previous.recorded_at)) / 1000
      }
      segment.push(position)
      if (!route) {
        status = { ...status, distanceM, elapsedS }
        return status
      }

      const here = pointOf(position)
      const nearest = nearestOnTrack(here, route)
      const offRouteM = nearest.distance
      // Para avisar solo cuenta lo que queda fuera incluso en el mejor caso de la precisión GPS.
      const margin = offRouteM - (position.accuracy_m ?? 0)
      warnStreak = margin >= options.warnM ? warnStreak + 1 : 0
      alertStreak = margin >= options.alertM ? alertStreak + 1 : 0
      okStreak = offRouteM < options.warnM ? okStreak + 1 : 0
      const confirmed = alertStreak >= options.confirmReadings ? 'alert'
        : warnStreak >= options.confirmReadings ? 'warning' : null
      // Un aviso se mantiene hasta confirmar el regreso, para que no parpadee con el ruido del GPS.
      const next = confirmed ?? (okStreak >= options.clearReadings ? 'none' : deviation)
      if (next === 'none') deviatedSince = null
      else if (deviation === 'none') deviatedSince = position.recorded_at
      deviation = next

      const i = Math.max(nearest.index, 1)
      const alongM = route.length > 1 ? cumulative[i - 1] + nearest.t * (cumulative[i] - cumulative[i - 1]) : 0
      status = {
        distanceM, elapsedS, offRouteM, deviation, deviatedSince, routeLengthM,
        alongM, remainingM: routeLengthM - alongM,
        backToRoute: { distanceM: offRouteM, bearingDeg: bearing(here, nearest.point), point: nearest.point },
      }
      return status
    },

    // Compara desde ahora con otro sendero (la persona tomó otra ruta): conserva el recorrido y quita el aviso.
    setRoute(next) {
      route = next
      measure()
      warnStreak = alertStreak = okStreak = 0
      deviation = 'none'
      deviatedSince = null
      status = { ...status, offRouteM: null, deviation, deviatedSince, routeLengthM, alongM: null, remainingM: null, backToRoute: null }
    },

    // Llamar al reanudar tras una pausa: el tramo pausado no suma distancia ni tiempo.
    startSegment() {
      if (segments.at(-1).length) segments.push([])
    },

    getStatus: () => status,
    positions: () => segments.flat(),
    // Para GPX: downloadGpx(nombre, título, nav.tracks()) de trazado.mjs.
    tracks,

    toGeoJSON(name = 'Recorrido') {
      return {
        type: 'Feature',
        geometry: { type: 'MultiLineString', coordinates: tracks() },
        properties: { name, distance_m: Math.round(distanceM), elapsed_s: Math.round(elapsedS),
          started_at: startedAt(), ended_at: endedAt() },
      }
    },

    // Trayectoria como ruta nueva, con los campos que usan las rutas de rutas.json.
    toRoute(name) {
      return {
        id: crypto.randomUUID(),
        name,
        track: tracks().flat(),
        distance: Math.round(distanceM / 100) / 10,
        minutes: Math.round(elapsedS / 60),
      }
    },
  }
}
