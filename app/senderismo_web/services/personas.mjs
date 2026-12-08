// Personas de la app: nombre y rol (profiles) y ficha para el rescate (emergency_info, migración 20261208010000).
// Una sola cuenta sirve para Senda y para AndesSAR; el rol rescatista se asigna en Supabase (docs/GPS_BACKEND.md).
import { supabase, must } from './supabase.mjs'
import { currentUser } from './auth.mjs'

export const INFO_FIELDS = ['phone', 'emergency_contact_name', 'emergency_contact_phone', 'blood_type', 'medical_notes', 'experience']
const missingTable = error => /emergency_info|relation|schema cache|does not exist/i.test(error?.message ?? '')
let infoTable = true

async function myId() {
  const user = await currentUser()
  if (!user) throw new Error('Inicia sesión para usar tu cuenta.')
  return user.id
}

// false si el servidor no tiene la tabla de fichas (falta la migración): la app no la pide.
export const infoAvailable = () => infoTable

export const setDisplayName = async name =>
  must(supabase.from('profiles').update({ display_name: name.trim() }).eq('id', await myId()).select().single())

// Ficha de una persona (la propia si no se indica). null si no la llenó, si RLS no la deja ver o si falta la migración.
export async function getEmergencyInfo(userId) {
  if (!infoTable) return null
  try {
    return await must(supabase.from('emergency_info').select('*').eq('user_id', userId ?? await myId()).maybeSingle())
  } catch (error) {
    if (!missingTable(error)) throw error
    infoTable = false
    console.warn('Supabase sin fichas para el rescate: aplica supabase/migrations/20261208010000_personas_y_misiones.sql')
    return null
  }
}

export async function saveEmergencyInfo(info) {
  if (!infoTable) throw new Error('El servidor todavía no guarda fichas para el rescate (falta una migración).')
  const clean = value => (typeof value === 'string' ? value.trim() : value) || null
  const row = { ...Object.fromEntries(INFO_FIELDS.map(key => [key, clean(info[key])])), user_id: await myId() }
  return must(supabase.from('emergency_info').upsert(row, { onConflict: 'user_id' }).select().single())
}

// Nombre, rol y ficha de una persona, para AndesSAR (RLS: la ficha solo mientras necesita rescate).
export async function getPerson(userId) {
  const [profile, info] = await Promise.all([
    must(supabase.from('profiles').select('id, display_name, role').eq('id', userId).maybeSingle()),
    getEmergencyInfo(userId).catch(() => null)])
  return profile && { ...profile, info }
}

export const listRescuers = () => must(supabase.from('profiles').select('id, display_name').eq('role', 'rescuer').order('display_name'))
