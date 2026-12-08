// Dónde está el backend (/api/pronostico y /api/meteo). En la web es el mismo servidor que sirve la app y las rutas no
// cambian. En Android la web va empaquetada en el teléfono y ahí no hay /api: se usa la dirección guardada en
// Más → Servidor de pronóstico o, si no hay, NATIVE_API. Con `adb reverse tcp:8000 tcp:8000`, 127.0.0.1:8000 del emulador
// o del teléfono por USB es el PC. scripts/preparar_android.py la reemplaza con ANDESGUARD_API_URL (HTTPS en producción).
export const NATIVE_API = 'http://127.0.0.1:8000'
const KEY = 'andesguard:api-base'

const native = () => globalThis.Capacitor?.isNativePlatform?.() === true
function saved() {
  try { return globalThis.localStorage?.getItem(KEY) || '' } catch { return '' }
}

export const apiBase = () => (saved() || (native() ? NATIVE_API : '')).replace(/\/+$/, '')

// `local` es la ruta a usar sin backend configurado (p. ej. resuelta desde otra carpeta).
export function apiUrl(path, local = path) {
  const base = apiBase()
  return base ? `${base}/${path.replace(/^\/+/, '')}` : local
}

// Mensaje cuando no hay respuesta del servidor (sin red, servidor apagado o dirección equivocada).
export const offlineMessage = () => `No hay conexión con el servidor de pronóstico (${apiBase() || 'este servidor'}). Revisa la red o la dirección en Más → Servidor de pronóstico.`

// Guarda la dirección del servidor; vacío vuelve a la predeterminada. Solo http(s), sin rutas ni credenciales.
export function setApiBase(value) {
  const text = String(value ?? '').trim()
  if (!text) {
    globalThis.localStorage?.removeItem(KEY)
    return ''
  }
  const url = new URL(text)
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error('Usa una dirección http(s) sin usuario, parámetros ni fragmentos.')
  }
  const base = url.origin + url.pathname.replace(/\/+$/, '')
  globalThis.localStorage?.setItem(KEY, base)
  return base
}
