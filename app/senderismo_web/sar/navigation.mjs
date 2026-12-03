// Shared SAR navigation. No dependency on Android APIs.
export const SAR_PAGES = Object.freeze(['sar','sar-sos','sar-misiones','sar-mapa','sar-meteo','sar-mas','sar-ventanas','sar-equipos','sar-informes'])
export const isSarPage = page => SAR_PAGES.includes(page)
const KEY = 'andesguard:sar:selected-mission:v1'
let remembered = null
function storageOrDefault(storage) {
  if (storage !== undefined) return storage
  try { return globalThis.localStorage } catch { return null }
}
export function rememberMission(id, storage) {
  remembered = typeof id === 'string' && id ? id : null
  try {
    const s = storageOrDefault(storage)
    if (remembered) s?.setItem(KEY, remembered)
    else s?.removeItem(KEY)
  } catch { /* session memory remains available */ }
}
export function resolveMission(missions, explicitId, storage) {
  const exists = id => missions.some(m => m.id === id)
  let decoded = explicitId
  try { if (explicitId && !exists(explicitId)) decoded = decodeURIComponent(explicitId) } catch { decoded = null }
  if (exists(decoded)) return decoded
  let stored = remembered
  try { const s = storageOrDefault(storage); if (s) stored = s.getItem(KEY) ?? remembered } catch { /* memory fallback */ }
  if (exists(stored)) return stored
  return missions[0]?.id ?? null
}
export function createHashGuard(initialHash = '') {
  let accepted = initialHash
  return {
    accept(hash) { accepted = hash },
    allow(next, dirty, ask, restore) {
      if (!dirty) return true
      if (next === accepted) return false // do not remount an unsaved editor
      if (ask()) return true
      restore(accepted)
      return false
    }
  }
}
