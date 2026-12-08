// Cuentas con correo y contraseña o con Google. La sesión queda guardada en el navegador y se renueva sola
// cuando hay conexión; sin conexión se sigue leyendo la sesión guardada.
import { supabase, must } from './supabase.mjs'
import { SUPABASE_URL, SUPABASE_KEY } from './config.mjs'

// Devuelve { user, session }: session es null si el proyecto pide confirmar el correo antes de entrar.
export const signUp = (email, password, displayName) =>
  must(supabase.auth.signUp({ email, password, options: { data: { display_name: displayName } } }))

// Google abre su página y vuelve a la app (Supabase → Authentication → URL Configuration debe permitir esta dirección).
// El botón aparece solo si el proveedor está activado en Supabase (/auth/v1/settings) y no en la app Android:
// Google no deja iniciar sesión dentro de un WebView.
export async function googleAvailable() {
  if (globalThis.Capacitor?.isNativePlatform?.()) return false
  try {
    const response = await fetch(`${SUPABASE_URL}/auth/v1/settings`, { headers: { apikey: SUPABASE_KEY } })
    return Boolean((await response.json()).external?.google)
  } catch {
    return false
  }
}
export const signInWithGoogle = () =>
  must(supabase.auth.signInWithOAuth({ provider: 'google', options: { redirectTo: location.origin + location.pathname } }))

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
