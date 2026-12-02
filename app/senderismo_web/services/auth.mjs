// Cuentas con correo y contraseña. La sesión queda guardada en el navegador y se renueva sola
// cuando hay conexión; sin conexión se sigue leyendo la sesión guardada.
import { supabase, must } from './supabase.mjs'

export const signUp = (email, password, displayName) =>
  must(supabase.auth.signUp({ email, password, options: { data: { display_name: displayName } } }))

export const signIn = (email, password) => must(supabase.auth.signInWithPassword({ email, password }))

export const signOut = () => must(supabase.auth.signOut())

export async function currentUser() {
  const { data } = await supabase.auth.getSession()
  return data.session?.user ?? null
}

// { id, display_name, role: 'hiker' | 'rescuer', created_at } o null sin sesión.
export async function getProfile() {
  const user = await currentUser()
  return user && must(supabase.from('profiles').select('*').eq('id', user.id).single())
}

export function onAuthChange(callback) {
  const { data } = supabase.auth.onAuthStateChange((_event, session) => callback(session?.user ?? null))
  return () => data.subscription.unsubscribe()
}
