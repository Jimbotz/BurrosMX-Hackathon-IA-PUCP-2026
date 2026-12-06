// Carga los servicios en línea bajo demanda: supabase-js (script clásico) y services/config.mjs.
// Falla si falta la configuración o no hay conexión; quien lo use sigue funcionando sin servidor.
const VENDOR = new URL('../vendor/supabase.js', import.meta.url).href
let loading = null

export function loadServices() {
  loading ??= (async () => {
    if (!globalThis.supabase) {
      await new Promise((resolve, reject) => document.head.append(Object.assign(document.createElement('script'),
        { src: VENDOR, onload: resolve, onerror: () => reject(new Error('No se pudo cargar vendor/supabase.js.')) })))
    }
    const [auth, incidents, expeditions, missions] = await Promise.all(
      ['auth', 'incidents', 'expeditions', 'missions'].map(name => import(`./${name}.mjs`)))
    return { auth, incidents, expeditions, missions }
  })()
  loading.catch(() => { loading = null })
  return loading
}
