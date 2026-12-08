// Por dónde va de verdad. Al empezar, la persona elige una ruta, pero es libre de tomar otra. Este módulo compara cada
// posición con todos los senderos conocidos y confirma un cambio solo tras varias lecturas seguidas, igual que el
// aviso de desvío. AndesSAR busca entonces en el sendero real y no en el que se eligió.
import { nearestOnTrack } from './navigation.mjs'

// Valores preliminares, no son umbrales de seguridad validados.
export const MATCH_DEFAULTS = {
  onTrailM: 60,         // a esta distancia de un sendero se considera que va por él
  maxAccuracyM: 25,     // la imprecisión del GPS amplía el margen, pero como mucho esto
  confirmReadings: 3,   // lecturas seguidas para confirmar un cambio
  logSize: 30,          // cambios que se guardan (expedition_members.route_log)
}

// Estados: los mismos valores que expedition_members.route_status.
export const ROUTE_STATUS = {
  approach: 'Camino al inicio',     // todavía no pisó ningún sendero
  on_planned: 'En la ruta elegida',
  on_other: 'En otra ruta',         // otra variante u otro destino de Senda
  off_trail: 'Fuera de los senderos', // ya pisó uno y ahora no está en ninguno
}

// routes: [{ id, track: [[lon, lat], …] }]. plannedId: la ruta que eligió (null si salió sin elegir).
// Estado: { status, routeId, since, log }. routeId es el sendero por el que va o, fuera de todos, el último que pisó.
export function createRouteMatcher({ routes, plannedId = null, ...overrides }) {
  const o = { ...MATCH_DEFAULTS, ...overrides }
  let state = { status: 'approach', routeId: null, since: null, log: [] }
  let candidate, streak = 0

  // Sendero de esta lectura, o null. Las variantes comparten tramos: primero la ruta elegida, luego la que ya
  // seguía y, si no está en ninguna de las dos, la más cercana.
  function trailAt(position) {
    const point = [position.longitude, position.latitude]
    const reach = o.onTrailM + Math.min(position.accuracy_m ?? 0, o.maxAccuracyM)
    // routes se lee en cada lectura: las rutas grabadas del usuario llegan después de iniciar sesión.
    const near = routes.filter(route => route.track?.length > 1).map(route => ({ id: route.id, d: nearestOnTrack(point, route.track).distance }))
      .filter(item => item.d <= reach).sort((a, b) => a.d - b.d)
    return [plannedId, state.routeId].find(id => id && near.some(item => item.id === id)) ?? near[0]?.id ?? null
  }

  return {
    // Devuelve el estado con changed: true en la lectura que confirma un cambio.
    update(position) {
      const id = trailAt(position)
      streak = id === candidate ? streak + 1 : 1
      candidate = id
      const status = id ? (id === plannedId ? 'on_planned' : 'on_other') : state.routeId ? 'off_trail' : 'approach'
      const routeId = id ?? state.routeId
      if (streak < o.confirmReadings || (status === state.status && routeId === state.routeId)) return { ...state, changed: false }
      const entry = { t: position.recorded_at, status, route: routeId }
      state = { status, routeId, since: position.recorded_at, log: [...state.log, entry].slice(-o.logSize) }
      return { ...state, changed: true }
    },
    get: () => state,
  }
}
