// Seguimiento GPS en primer plano. El proveedor es intercambiable para usar Capacitor después;
// ambos entregan posiciones con la forma { coords, timestamp } de la Geolocation API.
import { metres } from '../trazado.mjs'

export const DEFAULTS = {
  expeditionId: null,
  minIntervalMs: 5_000,     // como máximo una posición registrada cada 5 s
  maxAccuracyM: 30,         // lecturas menos precisas se descartan y marcan la señal como débil
  maxSpeedMps: 30,          // saltos más rápidos que esto (descontando la precisión) son inválidos
  signalTimeoutMs: 30_000,  // sin lecturas durante este tiempo, la señal se considera perdida
}

let batteryManager = null

export const webProvider = {
  watch(onFix, onError) {
    if (!globalThis.navigator?.geolocation) {
      onError({ code: 0 })
      return () => {}
    }
    if (!batteryManager) navigator.getBattery?.().then(b => { batteryManager = b }, () => {})
    // Pide el permiso de ubicación la primera vez.
    const id = navigator.geolocation.watchPosition(onFix, onError,
      { enableHighAccuracy: true, maximumAge: 0, timeout: 20_000 })
    return () => navigator.geolocation.clearWatch(id)
  },
  battery: () => batteryManager ? Math.round(batteryManager.level * 100) : null,
}

const ERRORS = { 0: 'unsupported', 1: 'permission_denied', 2: 'unavailable', 3: 'timeout' }
const blank = () => ({ status: 'idle', signal: null, error: null, lastPosition: null })

let state = blank()
let options = DEFAULTS
let provider = webProvider
let stopWatch = null, watchdog = null, lastAccepted = null, lastFixAt = 0
const positionSubscribers = new Set()
const stateSubscribers = new Set()

function setState(patch) {
  state = { ...state, ...patch }
  for (const callback of stateSubscribers) callback(state)
}

function release() {
  stopWatch?.()
  stopWatch = null
  clearInterval(watchdog)
  watchdog = null
}

function watch() {
  lastFixAt = Date.now()
  watchdog = setInterval(() => {
    if (Date.now() - lastFixAt > options.signalTimeoutMs && state.signal !== 'lost') setState({ signal: 'lost' })
  }, Math.min(5_000, options.signalTimeoutMs))
  const stop = provider.watch(onFix, onError)
  // El proveedor pudo fallar de inmediato (sin GPS o sin permiso).
  if (state.status === 'tracking') stopWatch = stop
  else stop()
}

const finite = value => Number.isFinite(value) ? value : null

function toPosition({ coords: c, timestamp }) {
  const valid = Number.isFinite(c.latitude) && Number.isFinite(c.longitude) &&
    Math.abs(c.latitude) <= 90 && Math.abs(c.longitude) <= 180 && (c.latitude !== 0 || c.longitude !== 0)
  if (!valid) return null
  return {
    id: crypto.randomUUID(),
    expedition_id: options.expeditionId,
    latitude: c.latitude,
    longitude: c.longitude,
    altitude_m: finite(c.altitude),
    accuracy_m: finite(c.accuracy),
    speed_mps: finite(c.speed),
    heading_deg: finite(c.heading),
    battery_percent: provider.battery?.() ?? null,
    recorded_at: new Date(finite(timestamp) ?? Date.now()).toISOString(),
  }
}

function isJump(a, b, seconds) {
  const distance = metres([a.longitude, a.latitude], [b.longitude, b.latitude])
  return distance - a.accuracy_m - b.accuracy_m > options.maxSpeedMps * seconds
}

function onFix(raw) {
  lastFixAt = Date.now()
  if (state.status !== 'tracking') return
  const position = toPosition(raw)
  if (!position) return
  if (position.accuracy_m === null || position.accuracy_m > options.maxAccuracyM) {
    if (state.signal !== 'weak') setState({ signal: 'weak' })
    return
  }
  if (lastAccepted) {
    const seconds = (Date.parse(position.recorded_at) - Date.parse(lastAccepted.recorded_at)) / 1000
    // Descarta duplicados, lecturas fuera de orden y las que llegan antes del intervalo.
    if (seconds * 1000 < options.minIntervalMs || isJump(lastAccepted, position, seconds)) return
  }
  lastAccepted = position
  setState({ signal: 'ok', error: null, lastPosition: position })
  for (const callback of positionSubscribers) callback(position)
}

function onError(error) {
  const code = ERRORS[error.code] ?? 'unavailable'
  if (code === 'permission_denied' || code === 'unsupported') {
    release()
    setState({ status: 'idle', signal: null, error: code })
  } else setState({ signal: 'lost', error: code })
}

export function startTracking(opts = {}) {
  if (state.status !== 'idle') return
  options = { ...DEFAULTS, ...opts }
  provider = opts.provider ?? webProvider
  lastAccepted = null
  setState({ ...blank(), status: 'tracking' })
  watch()
}

export function pauseTracking() {
  if (state.status !== 'tracking') return
  release()
  setState({ status: 'paused', signal: null })
}

export function resumeTracking() {
  if (state.status !== 'paused') return
  setState({ status: 'tracking' })
  watch()
}

export function stopTracking() {
  release()
  if (state.status !== 'idle') setState({ status: 'idle', signal: null, error: null })
}

export const getTrackingState = () => state

export function subscribePosition(callback) {
  positionSubscribers.add(callback)
  return () => positionSubscribers.delete(callback)
}

export function subscribeState(callback) {
  stateSubscribers.add(callback)
  return () => stateSubscribers.delete(callback)
}
