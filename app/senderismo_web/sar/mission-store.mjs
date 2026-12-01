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
  return {title, type: data.type, status: data.status, description, latitude, longitude}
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
    const fields = normalizeMission(data)
    const missions = list()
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
  return {list, save, remove}
}
