// Cliente único de Supabase. La página debe cargar antes <script src="…/vendor/supabase.js">,
// y services/config.mjs debe existir (copiar config.example.mjs).
import { SUPABASE_URL, SUPABASE_KEY } from './config.mjs'

// PKCE: al volver de Google la sesión llega como ?code= y no en el # que usa el enrutador de la app.
export const supabase = globalThis.supabase.createClient(SUPABASE_URL, SUPABASE_KEY, { auth: { flowType: 'pkce' } })

// supabase-js devuelve { data, error }: aquí el error se convierte en excepción.
export async function must(query) {
  const { data, error } = await query
  if (error) throw error
  return data
}

export const pick = (object, keys) => Object.fromEntries(keys.map(key => [key, object[key] ?? null]))
