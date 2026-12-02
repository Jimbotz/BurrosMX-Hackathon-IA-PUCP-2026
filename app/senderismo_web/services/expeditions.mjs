// Excursiones en el servidor y seguimiento del grupo.
import { supabase, must, pick } from './supabase.mjs'
import { currentUser } from './auth.mjs'

async function userId() {
  const user = await currentUser()
  if (!user) throw new Error('Inicia sesión para usar las funciones en línea.')
  return user.id
}

// Crea la excursión si no existe y le copia el estado local. Se puede repetir sin duplicar,
// por eso la sincronización la llama antes de enviar posiciones o un SOS.
export async function createExpedition(expedition) {
  await must(supabase.from('expeditions')
    .upsert(pick(expedition, ['id', 'route_id', 'status', 'started_at', 'ended_at']), { onConflict: 'id', ignoreDuplicates: true }))
  // Si quien sincroniza no es el dueño, RLS no actualiza ninguna fila y no es un error.
  await must(supabase.from('expeditions').update(pick(expedition, ['status', 'ended_at'])).eq('id', expedition.id))
}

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

export const listMembers = expeditionId => must(supabase.from('expedition_members')
  .select('user_id, sharing_enabled, joined_at, profile:profiles(display_name)').eq('expedition_id', expeditionId))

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
