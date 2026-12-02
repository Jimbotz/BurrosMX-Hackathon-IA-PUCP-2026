// Rutas grabadas por el usuario (tabla routes). Requiere conexión: la trayectoria sigue guardada
// en el dispositivo, así que se puede guardar como ruta más tarde.
import { supabase, must } from './supabase.mjs'

// route: el resultado de navigation.toRoute(nombre). Devuelve la fila guardada.
export function saveRoute(route) {
  return must(supabase.from('routes')
    .insert({ id: route.id, name: route.name, geometry: { type: 'LineString', coordinates: route.track } })
    .select().single())
}

// Rutas propias con el formato de rutas.json ({ id, name, track }), de la más reciente a la más antigua.
export async function listRoutes() {
  const rows = await must(supabase.from('routes').select('*').order('created_at', { ascending: false }))
  return rows.map(r => ({ id: r.id, name: r.name, track: r.geometry.coordinates, created_at: r.created_at }))
}
