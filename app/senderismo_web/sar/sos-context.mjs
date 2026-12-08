// Contexto de Senda para AndesSAR: dónde está la persona respecto de su ruta, qué planeaba, por dónde se llega
// en vehículo y qué tramo es el más expuesto según el modelo; y la misión que se crea a partir de un SOS o de
// una excursión vencida. Funciones puras: las usa tracking/sos-panel.mjs.
import { nearestOnTrack, bearing, compass } from '../tracking/navigation.mjs'
import { alongTrack, metresBetween } from '../acceso.mjs'
import { inRegion } from './search-geometry.mjs'

const REASON_TYPE = { 'Lesión': 'injured', 'Me perdí': 'missing', 'Mal tiempo': 'other', 'Otro': 'other' }
const ON_TRAIL_M = 50            // mismo umbral que la advertencia de desvío (NAV_DEFAULTS.warnM)
const SEARCH_WINDOW_M = 2000     // tramo de sendero a cada lado de la última posición
const SEARCH_MARGIN_M = 500      // margen alrededor de ese tramo
const M_PER_DEG = 111_195
const time = new Intl.DateTimeFormat('es-PE', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'America/Lima' })
const number = new Intl.NumberFormat('es-PE', { maximumFractionDigits: 1 })
const distance = m => m < 1000 ? `${Math.round(m / 10) * 10} m` : `${number.format(m / 1000)} km`
const PACE = { rapido: 'rápido', normal: 'normal', tranquilo: 'tranquilo' }
const name = route => route ? `${route.name}${route.wayName ? ` · ${route.wayName}` : ''}` : 'ruta desconocida'
const STATUS = { approach: 'camino al inicio', on_planned: 'en la ruta elegida', on_other: 'otra ruta', off_trail: 'fuera de los senderos' }

const cumulative = track => track.reduce((acc, point, i) => [...acc, i ? acc[i - 1] + metresBetween(track[i - 1], point) : 0], [])

// Posición respecto del sendero: km recorridos, distancia al sendero y hacia dónde queda.
export function trailContext(point, route) {
  const near = nearestOnTrack(point, route.track)
  return {
    alongM: alongTrack(route.track, near), totalM: cumulative(route.track).at(-1),
    offM: near.distance, onTrail: near.distance <= ON_TRAIL_M, towards: compass(bearing(point, near.point)), nearest: near.point
  }
}

// Punto más cercano al que llega un vehículo: el inicio A (donde deja el transporte) o la carretera de acceso.
export function nearestAccess(point, route, access, roads = []) {
  const options = access?.opciones ?? []
  let best = { name: options[0]?.ida.at(-1).a ?? route.origin, point: route.track[0], distanceM: metresBetween(point, route.track[0]) }
  roads.forEach((legs, o) => legs.forEach((leg, i) => {
    const item = options[o]?.ida[i]
    if (!item || item.modo === 'pie') return
    const near = nearestOnTrack(point, leg.coords)
    // Cerca del final la carretera y el inicio A son el mismo lugar: se nombra la A.
    if (near.distance < best.distanceM && metresBetween(near.point, route.track[0]) > 300) {
      best = { name: `carretera hacia ${item.a}`, point: near.point, distanceM: near.distance }
    }
  }))
  return best
}

// Tramo más expuesto en las próximas horas según el modelo de 3 km (/api/pronostico/<ruta>), con el índice de la
// app: grados por debajo de 8 °C más el viento máximo entre 5.
export function worstStretch(data, now = Date.now(), hours = 12) {
  if (!data?.puntos?.length || !data.ia?.length) return null
  const first = data.meta.horas.findIndex(hour => Date.parse(hour) + 3_600_000 > now)
  if (first === -1) return null
  const last = Math.min(data.meta.horas.length, first + hours)
  let worst = null
  data.puntos.forEach((point, k) => {
    let cold = Infinity, wind = 0
    for (let h = first; h < last; h++) {
      const [temp, , u, v] = data.ia[h][k]
      cold = Math.min(cold, temp)
      wind = Math.max(wind, Math.hypot(u, v) * 3.6)
    }
    const exposure = Math.max(0, 8 - cold) + wind / 5
    if (!worst || exposure > worst.exposure) worst = { km: point[3] / 1000, altitude: point[2], cell: data.celdas?.[k] ?? null, cold, wind, exposure }
  })
  return worst
}

// Sendero en el que hay que buscar: el que informa el teléfono (la persona pudo tomar otro) o, si todavía va camino al
// inicio o no hay dato, el que eligió al empezar. find(id) → ruta o null.
export function searchRoute(member, planned, find) {
  const real = member?.route_status && member.route_status !== 'approach' ? find(member.current_route_id) : null
  return real ?? planned ?? null
}

// Qué ruta eligió y por cuál va según el teléfono (expedition_members.route_status), con sus últimos cambios.
export function routeLines(member, planned, find) {
  if (!member?.route_status) return []
  const since = member.route_status_since ? ` desde las ${time.format(new Date(member.route_status_since))}` : ''
  const current = find(member.current_route_id)
  const lines = [{
    approach: `Aún no llega al sendero (camino al inicio)${since}`,
    on_planned: `Va por la ruta que eligió${since}`,
    on_other: `Tomó otra ruta${since}: ${name(current)}. Había elegido ${planned ? name(planned) : 'ninguna'}`,
    off_trail: `Fuera de los senderos conocidos${since}. Último sendero: ${name(current)}`,
  }[member.route_status]]
  const log = (member.route_log ?? []).slice(-4)
  if (log.length > 1) {
    lines.push(`Cambios: ${log.map(e => `${time.format(new Date(e.t))} ${STATUS[e.status] ?? e.status}${e.status === 'on_other' ? ` (${name(find(e.route))})` : ''}`).join(' → ')}`)
  }
  return lines
}

// Líneas de contexto para el panel y para la descripción de la misión. route: el sendero real (searchRoute).
export function contextLines({ route, trail, access, expedition, worst, late, member = null, planned = route, find = () => null }) {
  const lines = []
  if (route) lines.push(`Ruta: ${name(route)}`)
  lines.push(...routeLines(member, planned, find))
  if (trail) {
    lines.push(`Posición: km ${number.format(trail.alongM / 1000)} de ${number.format(trail.totalM / 1000)} · ${trail.onTrail
      ? 'en el sendero' : `a ${distance(trail.offM)} del sendero (queda al ${trail.towards})`}`)
  }
  const plan = expedition?.plan
  if (plan || expedition?.expected_return_at) {
    const parts = []
    if (plan?.ritmo) parts.push(`ritmo ${PACE[plan.ritmo] ?? plan.ritmo}`)
    if (plan?.inicio) parts.push(`salió ${time.format(new Date(plan.inicio))}`)
    if (expedition.expected_return_at) parts.push(`vuelta prevista ${time.format(new Date(expedition.expected_return_at))}`)
    lines.push(`Plan: ${parts.join(' · ')}`)
  }
  if (late) {
    lines.push(late.reason === 'contacto'
      ? `Sin señales desde el aviso de las ${time.format(new Date(late.since))} (${plan?.aviso?.tipo === 'bateria' ? 'batería por agotarse' : 'aviso adelantado'})`
      : `Vencida: ${late.minutes} min después de la vuelta prevista`)
  }
  if (expedition?.last_contact_at) lines.push(`Último contacto con el teléfono: ${time.format(new Date(expedition.last_contact_at))}`)
  if (access) lines.push(`Acceso en vehículo más cercano: ${access.name}, a ${distance(access.distanceM)} en línea recta`)
  if (worst) {
    lines.push(`Tramo más expuesto (modelo 3 km, próximas 12 h): km ${number.format(worst.km)}${worst.cell ? `, celda ${worst.cell.join(',')}` : ''} · mínima ${number.format(worst.cold)} °C · viento ${Math.round(worst.wind)} km/h`)
  }
  return lines
}

// Zona inicial de búsqueda: el sendero a ±2 km de la última posición y la posición misma, con 500 m de margen.
export function searchArea(point, route) {
  const cum = cumulative(route.track)
  const at = alongTrack(route.track, nearestOnTrack(point, route.track))
  const points = [...route.track.filter((_, i) => Math.abs(cum[i] - at) <= SEARCH_WINDOW_M), point]
  const lons = points.map(p => p[0]), lats = points.map(p => p[1])
  const dLat = SEARCH_MARGIN_M / M_PER_DEG, dLon = SEARCH_MARGIN_M / (M_PER_DEG * Math.cos(point[1] * Math.PI / 180))
  const [w, e, s, n] = [Math.min(...lons) - dLon, Math.max(...lons) + dLon, Math.min(...lats) - dLat, Math.max(...lats) + dLat]
  const vertices = [[w, s], [e, s], [e, n], [w, n]]
  return vertices.every(inRegion) ? vertices : null
}

// Nombre por defecto de una misión: a quién se busca, en qué ruta y quién la lleva.
export function missionTitle({ person = null, route = null, lead = null }) {
  return `${person || 'Persona sin identificar'} · ${route?.name ?? 'sin ruta'} · a cargo de ${lead || 'sin asignar'}`.slice(0, 100)
}

// Ficha para el rescate (emergency_info) en líneas para el panel y la misión. info null: no la llenó o no se ve.
const EXPERIENCE = { first: 'primera vez en montaña', some: 'algunas salidas', experienced: 'con experiencia en montaña' }
export function infoLines(info) {
  if (!info) return ['Sin ficha para el rescate.']
  const contact = [info.emergency_contact_name, info.emergency_contact_phone].filter(Boolean).join(', ')
  return [
    info.phone && `Teléfono: ${info.phone}`,
    contact && `Contacto de emergencia: ${contact}`,
    [info.blood_type && `Sangre ${info.blood_type}`, EXPERIENCE[info.experience]].filter(Boolean).join(' · '),
    info.medical_notes && `Salud: ${info.medical_notes}`,
  ].filter(Boolean)
}

// Misión precargada desde un SOS (incident) o desde una excursión vencida (sin incident).
// person: { id, name } de quien se busca; lead: { id, name } del rescatista que la crea y la lleva.
export function missionFromAlert({ incident = null, expedition = null, route = null, position = null, lines = [],
  person = null, lead = null }) {
  const title = missionTitle({ person: person?.name, route, lead: lead?.name })
  const head = incident ? `Motivo: ${incident.reason}.` : 'La excursión no volvió a tiempo y no pidió ayuda.'
  return {
    title,
    type: incident ? REASON_TYPE[incident.reason] ?? 'other' : 'missing',
    status: 'active',
    description: [head, ...lines.filter(line => !line.startsWith('Ruta:'))].join(' ').slice(0, 500),
    latitude: position?.[1] ?? null, longitude: position?.[0] ?? null,
    incident_id: incident?.id ?? null, expedition_id: expedition?.id ?? incident?.expedition_id ?? null,
    route_id: route?.id ?? expedition?.route_id ?? null,
    subject_user_id: person?.id ?? incident?.user_id ?? expedition?.owner_id ?? null, subject_name: person?.name ?? null,
    assigned_to: lead?.id ?? null, assigned_name: lead?.name ?? null
  }
}
