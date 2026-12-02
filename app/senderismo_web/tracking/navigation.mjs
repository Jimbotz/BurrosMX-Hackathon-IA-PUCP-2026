// Registro de la trayectoria real y comparación con la ruta planeada.
// Recibe posiciones con el formato de gps.mjs; las rutas son listas [lon, lat] como en rutas.json.
import { metres } from '../trazado.mjs'

// Valores preliminares, no son umbrales de seguridad validados.
export const NAV_DEFAULTS = {
  warnM: 50,           // advertencia por desviación
  alertM: 100,         // alerta por desviación
  confirmReadings: 3,  // lecturas consecutivas para confirmar
}

const METRES_PER_DEGREE = 12_742_017.6 * Math.PI / 360  // mismo radio terrestre que metres()

// Distancia en metros del punto al segmento más cercano. Proyección plana local: basta a escala de sendero.
export function distanceToTrack([lon, lat], track) {
  const kx = METRES_PER_DEGREE * Math.cos(lat * Math.PI / 180), ky = METRES_PER_DEGREE
  const local = ([x, y]) => [(x - lon) * kx, (y - lat) * ky]
  let best = track.length ? Math.hypot(...local(track[0])) : Infinity
  for (let i = 1; i < track.length; i++) {
    const [ax, ay] = local(track[i - 1]), [bx, by] = local(track[i])
    const dx = bx - ax, dy = by - ay, length = dx * dx + dy * dy
    const t = length ? Math.max(0, Math.min(1, -(ax * dx + ay * dy) / length)) : 0
    best = Math.min(best, Math.hypot(ax + t * dx, ay + t * dy))
  }
  return best
}

const pointOf = position => [position.longitude, position.latitude]

export function createNavigation({ route = null, ...overrides } = {}) {
  const options = { ...NAV_DEFAULTS, ...overrides }
  const segments = [[]]
  let distanceM = 0, elapsedS = 0, warnStreak = 0, alertStreak = 0
  let status = { distanceM, elapsedS, offRouteM: null, deviation: 'none' }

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

      const offRouteM = route ? distanceToTrack(pointOf(position), route) : null
      // Solo cuenta lo que queda fuera incluso suponiendo el mejor caso de la precisión GPS.
      const margin = offRouteM === null ? -Infinity : offRouteM - (position.accuracy_m ?? 0)
      warnStreak = margin >= options.warnM ? warnStreak + 1 : 0
      alertStreak = margin >= options.alertM ? alertStreak + 1 : 0
      const deviation = alertStreak >= options.confirmReadings ? 'alert'
        : warnStreak >= options.confirmReadings ? 'warning' : 'none'
      status = { distanceM, elapsedS, offRouteM, deviation }
      return status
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
