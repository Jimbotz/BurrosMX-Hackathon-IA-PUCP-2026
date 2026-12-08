// Excursiones en el servidor y seguimiento del grupo.
import { supabase, must, pick } from './supabase.mjs'
import { currentUser } from './auth.mjs'

async function userId() {
  const user = await currentUser()
  if (!user) throw new Error('Inicia sesión para usar las funciones en línea.')
  return user.id
}

// Plan de salida (migración 20261206000000). Si el proyecto aún no la tiene, se sigue sin esas columnas.
const PLAN = ['plan', 'expected_return_at', 'expected_contact_at']
let planColumns = true
const missingColumn = error => /plan|expected_|last_contact|column|schema cache/i.test(error?.message ?? '')
async function withPlan(run) {
  if (planColumns) {
    try { return await run(PLAN) } catch (error) {
      if (!missingColumn(error)) throw error
      planColumns = false
      console.warn('Supabase sin plan de salida: aplica supabase/migrations/20261206000000_plan_salida_y_misiones.sql')
    }
  }
  return run([])
}

// Ruta real de cada integrante (migración 20261208000000), en su fila de expedition_members.
const ROUTE = ['current_route_id', 'route_status', 'route_status_since', 'route_log']
let routeColumns = true
const pushedRoute = new Map()  // excursión → último estado enviado: la sincronización no lo reenvía cada 15 s

// Crea la excursión si no existe y le copia el estado local. Se puede repetir sin duplicar,
// por eso la sincronización la llama antes de enviar posiciones o un SOS.
export async function createExpedition(expedition) {
  await withPlan(extra => must(supabase.from('expeditions')
    .upsert(pick(expedition, ['id', 'route_id', 'status', 'started_at', 'ended_at', ...extra]), { onConflict: 'id', ignoreDuplicates: true })))
  // Si quien sincroniza no es el dueño, RLS no actualiza ninguna fila y no es un error.
  await withPlan(extra => must(supabase.from('expeditions').update(pick(expedition, ['status', 'ended_at', ...extra])).eq('id', expedition.id)))
  await pushRouteStatus(expedition)
}

// Por dónde va (tracking/ruta-real.mjs). Solo si comparte su ubicación: quien la ocultó tampoco dice su sendero.
async function pushRouteStatus(expedition) {
  const sent = `${expedition.route_status}|${expedition.current_route_id}|${expedition.route_status_since}`
  if (!routeColumns || !expedition.route_status || expedition.sharing === false || pushedRoute.get(expedition.id) === sent) return
  try {
    await must(supabase.from('expedition_members').update(pick(expedition, ROUTE))
      .eq('expedition_id', expedition.id).eq('user_id', await userId()))
    pushedRoute.set(expedition.id, sent)
  } catch (error) {
    if (!missingColumn(error)) throw error
    routeColumns = false
    console.warn('Supabase sin ruta real: aplica supabase/migrations/20261208000000_ruta_real.sql')
  }
}

// Excursiones abiertas que el rescatista puede ver (RLS: con SOS abierto o vencidas), con el nombre del dueño.
// [] si el proyecto aún no tiene el plan de salida.
export async function listRescueExpeditions() {
  if (!planColumns) return []
  try {
    // !expeditions_owner_id_fkey: expedition_members también une expeditions con profiles y la consulta sería ambigua.
    return await must(supabase.from('expeditions').select('*, owner:profiles!expeditions_owner_id_fkey(display_name)').neq('status', 'finished'))
  } catch (error) {
    if (missingColumn(error)) return []
    throw error
  }
}

export const getExpeditionRow = id => must(supabase.from('expeditions').select('*').eq('id', id).maybeSingle())

// Une al usuario a la excursión cuyo id le compartieron y la devuelve.
export async function joinExpedition({ expeditionId, sharing = true }) {
  const user_id = await userId()
  await must(supabase.from('expedition_members')
    .upsert({ expedition_id: expeditionId, user_id, sharing_enabled: sharing },
      { onConflict: 'expedition_id,user_id', ignoreDuplicates: true }))
  return must(supabase.from('expeditions').select('*').eq('id', expeditionId).single())
}

export async function setSharing(expeditionId, enabled) {
  await must(supabase.from('expedition_members').update({ sharing_enabled: enabled })
    .eq('expedition_id', expeditionId).eq('user_id', await userId()))
}

// Integrantes con su nombre y, si el proyecto tiene la migración, por dónde va cada uno.
export async function listMembers(expeditionId) {
  const query = extra => must(supabase.from('expedition_members')
    .select(['user_id', 'sharing_enabled', 'joined_at', ...extra, 'profile:profiles(display_name)'].join(', ')).eq('expedition_id', expeditionId))
  if (routeColumns) {
    try { return await query(ROUTE) } catch (error) {
      if (!missingColumn(error)) throw error
      routeColumns = false
    }
  }
  return query([])
}

// Última posición visible de cada integrante (las de quienes no comparten no llegan, por RLS).
export async function listGroupPositions(expeditionId) {
  const rows = await must(supabase.from('gps_positions').select('*')
    .eq('expedition_id', expeditionId).order('recorded_at', { ascending: false }).limit(500))
  return [...new Map(rows.reverse().map(row => [row.user_id, row])).values()]
}

// Llama a callback(posición) con cada posición nueva del grupo. Devuelve la función para cancelar.
export function subscribeGroupPositions(expeditionId, callback) {
  const channel = supabase.channel(`grupo-${expeditionId}-${crypto.randomUUID()}`)
    .on('postgres_changes', { event: 'INSERT', schema: 'public', table: 'gps_positions', filter: `expedition_id=eq.${expeditionId}` },
      payload => callback(payload.new))
    .subscribe()
  return () => supabase.removeChannel(channel)
}
