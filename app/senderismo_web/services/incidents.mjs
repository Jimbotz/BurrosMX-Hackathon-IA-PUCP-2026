// SOS: se guarda primero en el dispositivo como 'pending' y solo pasa a 'sent' cuando el servidor lo confirma.
// Comunicación interna del prototipo, no conectada con los servicios de emergencia de Perú.
import { supabase, must, pick } from './supabase.mjs'
import { currentUser } from './auth.mjs'
import { createExpedition } from './expeditions.mjs'
import { getExpedition, saveIncident, listLocalIncidents } from '../tracking/offline.mjs'

const COLUMNS = ['id', 'expedition_id', 'latitude', 'longitude', 'accuracy_m', 'battery_percent', 'reason', 'recorded_at']

async function send(incident) {
  try {
    const expedition = await getExpedition(incident.expedition_id)
    if (expedition) await createExpedition(expedition)
    // Si ya había llegado en un intento anterior, el servidor lo ignora y también cuenta como recibido.
    await must(supabase.from('incidents').upsert(pick(incident, COLUMNS), { onConflict: 'id', ignoreDuplicates: true }))
    incident = { ...incident, status: 'sent', last_error: null }
  } catch (error) {
    incident = { ...incident, last_error: error.message ?? String(error) }
  }
  await saveIncident(incident)
  return incident
}

// position: la última de gps.mjs (o null). Devuelve el SOS con status 'sent' o, si no se pudo enviar,
// 'pending' y last_error; en ese caso retryPendingIncidents lo reintenta.
export async function createIncident({ expeditionId, reason, position = null }) {
  const incident = {
    id: crypto.randomUUID(),
    expedition_id: expeditionId,
    reason,
    latitude: position?.latitude ?? null,
    longitude: position?.longitude ?? null,
    accuracy_m: position?.accuracy_m ?? null,
    battery_percent: position?.battery_percent ?? null,
    recorded_at: new Date().toISOString(),
    status: 'pending',
  }
  await saveIncident(incident)
  return send(incident)
}

export async function retryPendingIncidents() {
  const pending = (await listLocalIncidents()).filter(i => i.status === 'pending')
  const results = []
  for (const incident of pending) results.push(await send(incident))
  return results
}

// Incidentes visibles para el usuario (un rescatista ve todos), del más reciente al más antiguo.
export const listIncidents = ({ openOnly = false } = {}) => {
  let query = supabase.from('incidents')
    .select('*, reporter:profiles!incidents_user_id_fkey(display_name)')
    .order('received_at', { ascending: false })
  if (openOnly) query = query.neq('status', 'closed')
  return must(query)
}

// Llama a callback(incidente, 'INSERT' | 'UPDATE') en tiempo real. Devuelve la función para cancelar.
export function subscribeIncidents(callback) {
  const channel = supabase.channel(`incidentes-${crypto.randomUUID()}`)
    .on('postgres_changes', { event: '*', schema: 'public', table: 'incidents' },
      payload => callback(payload.new, payload.eventType))
    .subscribe()
  return () => supabase.removeChannel(channel)
}

async function changeStatus(incidentId, status, from) {
  const user = await currentUser()
  if (!user) throw new Error('Inicia sesión como rescatista.')
  const patch = status === 'acknowledged' ? { status, assigned_operator_id: user.id } : { status }
  const rows = await must(supabase.from('incidents').update(patch).eq('id', incidentId).in('status', from).select())
  if (!rows.length) throw new Error('No se pudo actualizar: no existe, ya cambió de estado o tu cuenta no es de rescatista.')
  return rows[0]
}

export const acknowledgeIncident = incidentId => changeStatus(incidentId, 'acknowledged', ['sent'])
export const closeIncident = incidentId => changeStatus(incidentId, 'closed', ['sent', 'acknowledged'])
