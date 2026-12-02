// Envío de lo guardado en el dispositivo cuando hay conexión.
import { supabase, must, pick } from './supabase.mjs'
import { createExpedition } from './expeditions.mjs'
import { retryPendingIncidents } from './incidents.mjs'
import { getExpedition, autoSync, watchConnectivity } from '../tracking/offline.mjs'

const COLUMNS = ['id', 'expedition_id', 'latitude', 'longitude', 'altitude_m', 'accuracy_m', 'speed_mps',
  'heading_deg', 'battery_percent', 'recorded_at']

// `send` para syncPending/autoSync: rechaza si el servidor no confirmó, así las posiciones siguen pendientes.
// Las posiciones sin excursión no se envían (el servidor las exige) y se descartan de la cola.
export async function syncPositions(positions) {
  const sendable = positions.filter(p => p.expedition_id)
  for (const id of new Set(sendable.map(p => p.expedition_id))) {
    const expedition = await getExpedition(id)
    if (expedition) await createExpedition(expedition)
  }
  if (sendable.length) {
    await must(supabase.from('gps_positions')
      .upsert(sendable.map(p => pick(p, COLUMNS)), { onConflict: 'id', ignoreDuplicates: true }))
  }
}

// Envía posiciones y SOS pendientes al recuperar la conexión y periódicamente. Devuelve la función para detener.
// onResult recibe { sent } o { error } tras cada intento de enviar posiciones.
export function startSync({ onResult = () => {}, intervalMs = 15_000 } = {}) {
  const stopPositions = autoSync(syncPositions, { intervalMs, onResult })
  const retry = () => navigator.onLine && retryPendingIncidents().catch(() => {})
  const stopWatching = watchConnectivity(online => online && retry())
  const timer = setInterval(retry, intervalMs)
  return () => {
    stopPositions()
    stopWatching()
    clearInterval(timer)
  }
}
