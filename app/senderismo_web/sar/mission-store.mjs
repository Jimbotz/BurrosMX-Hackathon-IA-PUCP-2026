import {buildSearchPlan, inRegion} from './search-geometry.mjs'

export const MISSION_STATES = {
  planned: 'Planificada', active: 'En curso', closed: 'Cerrada'
}
export const MISSION_TYPES = {
  missing: 'Persona extraviada', injured: 'Persona lesionada', reconnaissance: 'Reconocimiento', other: 'Otra'
}
export const STORAGE_KEY = 'andesguard:sar:missions:v1'

export function normalizeMission(data) {
  const title = String(data.title ?? '').trim()
  if (!title || title.length > 100) throw new Error('Escribe un título de 1 a 100 caracteres.')
  if (!Object.hasOwn(MISSION_TYPES, data.type)) throw new Error('Tipo de misión inválido.')
  if (!Object.hasOwn(MISSION_STATES, data.status)) throw new Error('Estado inválido.')
  const description = String(data.description ?? '').trim()
  if (description.length > 500) throw new Error('La descripción supera 500 caracteres.')
  const hasLat = data.latitude != null && String(data.latitude).trim() !== ''
  const hasLon = data.longitude != null && String(data.longitude).trim() !== ''
  if (hasLat !== hasLon) throw new Error('Introduce ambas coordenadas o ninguna.')
  const latitude = hasLat ? Number(data.latitude) : null
  const longitude = hasLon ? Number(data.longitude) : null
  if (hasLat && (!Number.isFinite(latitude) || !Number.isFinite(longitude) || Math.abs(latitude) > 90 || Math.abs(longitude) > 180)) {
    throw new Error('Las coordenadas no son válidas.')
  }
  return {title, type: data.type, status: data.status, description, latitude, longitude, ...links(data)}
}

// Vínculos con Senda: el SOS, la excursión y la ruta de donde salió la misión (o null si se creó a mano).
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
function links(data) {
  const id = key => {
    const value = data[key] || null  // '' de un formulario = sin vínculo
    if (value !== null && !UUID.test(value)) throw new Error('Vínculo con Senda inválido.')
    return value
  }
  const route = data.route_id ?? null
  if (route !== null && (typeof route !== 'string' || route.length > 60)) throw new Error('Ruta inválida.')
  // Persona buscada y rescatista a cargo (cuentas de la app), con su nombre para verlo sin conexión.
  const name = key => {
    const value = data[key] == null || String(data[key]).trim() === '' ? null : String(data[key]).trim()
    if (value !== null && value.length > 80) throw new Error('Nombre demasiado largo.')
    return value
  }
  return {incident_id: id('incident_id'), expedition_id: id('expedition_id'), route_id: route,
    subject_user_id: id('subject_user_id'), subject_name: name('subject_name'),
    assigned_to: id('assigned_to'), assigned_name: name('assigned_name')}
}

export function createMissionStore(storage = globalThis.localStorage, makeId = () => globalThis.crypto.randomUUID()) {
  function list() {
    const raw = storage.getItem(STORAGE_KEY)
    const missions = raw === null ? [] : JSON.parse(raw)
    if (!Array.isArray(missions)) throw new Error('El almacenamiento de misiones no es válido.')
    return missions
  }
  function write(missions) {
    storage.setItem(STORAGE_KEY, JSON.stringify(missions))
  }
  function save(data, id = null) {
    const missions = list()
    const previous = id === null ? null : missions.find(m => m.id === id)
    // Editar desde el formulario no borra los vínculos con Senda que la misión ya tenía.
    const fields = normalizeMission({...(previous ? links(previous) : {}), ...data})
    const now = new Date().toISOString()
    const index = id === null ? -1 : missions.findIndex(m => m.id === id)
    if (id !== null && index === -1) throw new Error('La misión ya no existe.')
    const mission = index === -1
      ? {id: makeId(), ...fields, created_at: now, updated_at: now}
      : {...missions[index], ...fields, updated_at: now}
    if (index === -1) missions.unshift(mission)
    else missions[index] = mission
    write(missions)
    return mission
  }
  function remove(id) {
    write(list().filter(m => m.id !== id))
  }
  function saveSearchPlan(id, {latitude, longitude, vertices, grid = 3}) {
    const missions = list()
    const index = missions.findIndex(m => m.id === id)
    if (index < 0) throw new Error('La misión ya no existe.')
    const fields = normalizeMission({...missions[index], latitude, longitude})
    if (fields.latitude !== null && !inRegion([fields.longitude, fields.latitude])) {
      throw new Error('La posición debe estar dentro de la cobertura regional.')
    }
    const search_plan = vertices === null ? null : buildSearchPlan(vertices, grid)
    const mission = {...missions[index], ...fields, search_plan, updated_at: new Date().toISOString()}
    missions[index] = mission
    write(missions)
    return mission
  }
  // Misiones compartidas (Supabase): se agregan las nuevas y se reemplazan las locales más antiguas.
  function merge(remote) {
    const missions = list()
    for (const item of remote) {
      const index = missions.findIndex(m => m.id === item.id)
      if (index === -1) missions.push(item)
      else if (Date.parse(item.updated_at) > Date.parse(missions[index].updated_at)) missions[index] = item
    }
    missions.sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at))
    write(missions)
    return missions
  }
  return {list, save, remove, saveSearchPlan, merge}
}
