// Misiones de AndesSAR compartidas entre rescatistas (tabla missions, solo rol rescuer por RLS).
import { supabase, must, pick } from './supabase.mjs'

const COLUMNS = ['id', 'incident_id', 'expedition_id', 'route_id', 'title', 'type', 'status', 'description',
  'latitude', 'longitude', 'search_plan', 'created_at', 'updated_at']

export const pushMission = mission => must(supabase.from('missions').upsert(pick(mission, COLUMNS), { onConflict: 'id' }))
export const listMissions = () => must(supabase.from('missions').select(COLUMNS.join(',')).order('updated_at', { ascending: false }))
export const deleteMission = id => must(supabase.from('missions').delete().eq('id', id))
// La misión que ya existe para un SOS (índice único: una por SOS), o null.
export const missionForIncident = async incidentId =>
  (await must(supabase.from('missions').select(COLUMNS.join(',')).eq('incident_id', incidentId).limit(1)))[0] ?? null
