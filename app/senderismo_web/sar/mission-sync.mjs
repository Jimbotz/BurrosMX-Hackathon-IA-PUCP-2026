// Copia las misiones del dispositivo a Supabase y trae las del equipo. Es opcional: sin sesión de rescatista,
// sin conexión o sin la migración 20261206000000 las misiones siguen funcionando solo en este dispositivo.
import { loadServices } from '../services/cargar.mjs'

async function online() {
  const services = await loadServices()
  return await services.auth.currentUser() ? services : null
}

// Trae las misiones compartidas y las mezcla con las locales. Devuelve true si hubo sincronización.
export async function pullMissions(store) {
  try {
    const services = await online()
    if (!services) return false
    store.merge(await services.missions.listMissions())
    return true
  } catch (error) {
    console.warn('Misiones compartidas no disponibles:', error.message)
    return false
  }
}

export async function pushMission(mission) {
  try {
    const services = await online()
    if (services) await services.missions.pushMission(mission)
  } catch (error) {
    console.warn('No se pudo compartir la misión:', error.message)
  }
}

export async function deleteSharedMission(id) {
  try {
    const services = await online()
    if (services) await services.missions.deleteMission(id)
  } catch (error) {
    console.warn('No se pudo borrar la misión compartida:', error.message)
  }
}
