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

// Una ruta grabada por id, con el mismo formato; null si no existe o RLS no la deja ver
// (se ve la propia, la de mi grupo y la de una excursión que necesita rescate).
export async function getRoute(id) {
  const row = await must(supabase.from('routes').select('*').eq('id', id).maybeSingle())
  return row && { id: row.id, name: row.name, track: row.geometry.coordinates, created_at: row.created_at }
}
