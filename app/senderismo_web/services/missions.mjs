// Misiones de AndesSAR compartidas entre rescatistas (tabla missions, solo rol rescuer por RLS).
// Cada misión puede centrarse en una persona (subject_user_id) y quedar a cargo de un rescatista (assigned_to),
// columnas de la migración 20261208010000; sin ella se comparten sin esos vínculos.
import { supabase, must, pick } from './supabase.mjs'

const BASE = ['id', 'incident_id', 'expedition_id', 'route_id', 'title', 'type', 'status', 'description',
  'latitude', 'longitude', 'search_plan', 'created_at', 'updated_at']
const PEOPLE = ['subject_user_id', 'assigned_to']
const NAMES = 'subject:profiles!missions_subject_user_id_fkey(display_name), lead:profiles!missions_assigned_to_fkey(display_name)'
let people = true
const missingColumn = error => /subject_user_id|assigned_to|missions_.*_fkey|relationship|column|schema cache/i.test(error?.message ?? '')

async function withPeople(run) {
  if (people) {
    try { return await run(true) } catch (error) {
      if (!missingColumn(error)) throw error
      people = false
      console.warn('Supabase sin persona ni responsable en las misiones: aplica supabase/migrations/20261208010000_personas_y_misiones.sql')
    }
  }
  return run(false)
}
const columns = full => (full ? [...BASE, ...PEOPLE] : BASE)
// Los nombres viajan con la misión para verlos sin conexión (subject_name, assigned_name).
const named = ({ subject, lead, ...row }) => ({ ...row, subject_name: subject?.display_name ?? null, assigned_name: lead?.display_name ?? null })
const select = full => full ? `${columns(true).join(',')}, ${NAMES}` : BASE.join(',')

export const pushMission = mission => withPeople(full => {
  const row = pick(mission, columns(full))
  if (row.assigned_to == null) delete row.assigned_to  // sin responsable: queda a cargo de quien la sube (default)
  return must(supabase.from('missions').upsert(row, { onConflict: 'id' }))
})
export const listMissions = () => withPeople(async full =>
  (await must(supabase.from('missions').select(select(full)).order('updated_at', { ascending: false }))).map(named))
export const deleteMission = id => must(supabase.from('missions').delete().eq('id', id))
// La misión que ya existe para un SOS (índice único: una por SOS), o null.
export const missionForIncident = incidentId => withPeople(async full =>
  (await must(supabase.from('missions').select(select(full)).eq('incident_id', incidentId).limit(1))).map(named)[0] ?? null)
