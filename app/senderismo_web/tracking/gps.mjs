// Seguimiento GPS en primer plano. El proveedor es intercambiable para usar Capacitor después;
// ambos entregan posiciones con la forma { coords, timestamp } de la Geolocation API.
import { metres } from '../trazado.mjs'

export const DEFAULTS = {
  expeditionId: null,
  minIntervalMs: 5_000,     // como máximo una posición registrada cada 5 s
  maxAccuracyM: 30,         // lecturas menos precisas se descartan y marcan la señal como débil
  maxSpeedMps: 30,          // saltos más rápidos que esto (descontando la precisión) son inválidos
  signalTimeoutMs: 30_000,  // sin lecturas durante este tiempo, la señal se considera perdida
  // Ahorro de batería: tras `stillAfterMs` sin alejarse más de `stillRadiusM`, apaga el GPS y lo
  // vuelve a encender cada `idleIntervalMs` para comprobar si hubo movimiento.
  powerSave: true,
  stillRadiusM: 15,
  stillAfterMs: 120_000,
  idleIntervalMs: 60_000,
  lowBatteryPercent: 20,         // con batería igual o menor, registra como máximo cada `lowBatteryIntervalMs`
  lowBatteryIntervalMs: 15_000,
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
const blank = () => ({ status: 'idle', signal: null, error: null, lastPosition: null, power: 'normal' })

let state = blank()
let options = DEFAULTS
let provider = webProvider
let stopWatch = null, watchdog = null, lastAccepted = null, lastFixAt = 0
let idleTimer = null, anchor = null, stillSince = 0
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
  clearTimeout(idleTimer)
  idleTimer = null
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

const distance = (a, b) => metres([a.longitude, a.latitude], [b.longitude, b.latitude])
const isJump = (a, b, seconds) => distance(a, b) - a.accuracy_m - b.accuracy_m > options.maxSpeedMps * seconds

function goIdle() {
  release()
  if (state.power !== 'idle') setState({ power: 'idle' })
  idleTimer = setTimeout(() => {
    idleTimer = null
    if (state.status === 'tracking') watch()
  }, options.idleIntervalMs)
}

function checkStillness(position) {
  if (!anchor || distance(anchor, position) > Math.max(options.stillRadiusM, position.accuracy_m)) {
    anchor = position
    stillSince = Date.parse(position.recorded_at)
    if (state.power === 'idle') setState({ power: 'normal' })  // se movió: vuelve al registro continuo
  } else if (state.power === 'idle' || Date.parse(position.recorded_at) - stillSince >= options.stillAfterMs) {
    goIdle()
  }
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
    const lowBattery = position.battery_percent !== null && position.battery_percent <= options.lowBatteryPercent
    const interval = lowBattery ? Math.max(options.minIntervalMs, options.lowBatteryIntervalMs) : options.minIntervalMs
    // Descarta duplicados, lecturas fuera de orden y las que llegan antes del intervalo.
    if (seconds * 1000 < interval || isJump(lastAccepted, position, seconds)) return
  }
  lastAccepted = position
  setState({ signal: 'ok', error: null, lastPosition: position })
  for (const callback of positionSubscribers) callback(position)
  if (options.powerSave && state.status === 'tracking') checkStillness(position)
}

function onError(error) {
  const code = ERRORS[error.code] ?? 'unavailable'
  if (code === 'permission_denied' || code === 'unsupported') {
    release()
    setState({ status: 'idle', signal: null, error: code, power: 'normal' })
  } else setState({ signal: 'lost', error: code })
}

export function startTracking(opts = {}) {
  if (state.status !== 'idle') return
  options = { ...DEFAULTS, ...opts }
  provider = opts.provider ?? webProvider
  lastAccepted = null
  anchor = null
  setState({ ...blank(), status: 'tracking' })
  watch()
}

export function pauseTracking() {
  if (state.status !== 'tracking') return
  release()
  setState({ status: 'paused', signal: null, power: 'normal' })
}

export function resumeTracking() {
  if (state.status !== 'paused') return
  anchor = null
  setState({ status: 'tracking' })
  watch()
}

export function stopTracking() {
  release()
  if (state.status !== 'idle') setState({ status: 'idle', signal: null, error: null, power: 'normal' })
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
