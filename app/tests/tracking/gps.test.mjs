// node --test "app/tests/tracking/*.test.mjs"
import test from 'node:test'
import assert from 'node:assert/strict'
import {
  startTracking, pauseTracking, resumeTracking, stopTracking,
  getTrackingState, subscribePosition,
} from '../../senderismo_web/tracking/gps.mjs'

function fakeProvider() {
  const p = {
    watches: 0, stopped: 0,
    watch(onFix, onError) { p.watches++; p.fix = onFix; p.fail = onError; return () => p.stopped++ },
    battery: () => 70,
  }
  return p
}

const T0 = Date.parse('2026-12-01T19:00:00Z')
const fix = (seconds, { lat = -9, lon = -77.6, accuracy = 12 } = {}) => ({
  timestamp: T0 + seconds * 1000,
  coords: { latitude: lat, longitude: lon, accuracy, altitude: 4200, speed: 1.2, heading: NaN },
})

test('acepta posiciones válidas con el formato del contrato y filtra las inválidas', () => {
  const provider = fakeProvider()
  const received = []
  const unsubscribe = subscribePosition(p => received.push(p))
  startTracking({ provider, expeditionId: 'exp-1' })

  provider.fix(fix(0))
  provider.fix(fix(0))                                  // duplicado
  provider.fix(fix(2, { lat: -9.0001 }))                // antes del intervalo
  provider.fix(fix(10, { accuracy: 80 }))               // poco preciso
  assert.equal(getTrackingState().signal, 'weak')
  provider.fix(fix(12, { lat: -9.05 }))                 // salto de ~5,5 km en 12 s
  provider.fix(fix(15, { lat: 0, lon: 0 }))             // coordenada nula
  provider.fix(fix(20, { lat: -9.0002 }))

  assert.equal(received.length, 2)
  assert.deepEqual(Object.keys(received[0]).sort(), ['accuracy_m', 'altitude_m', 'battery_percent', 'expedition_id',
    'heading_deg', 'id', 'latitude', 'longitude', 'recorded_at', 'speed_mps'])
  assert.equal(received[0].expedition_id, 'exp-1')
  assert.equal(received[0].heading_deg, null)
  assert.equal(received[0].battery_percent, 70)
  assert.equal(received[0].recorded_at, '2026-12-01T19:00:00.000Z')
  assert.notEqual(received[0].id, received[1].id)
  assert.equal(getTrackingState().signal, 'ok')
  assert.equal(getTrackingState().lastPosition, received[1])

  unsubscribe()
  provider.fix(fix(30))
  assert.equal(received.length, 2)
  stopTracking()
})

test('pausar y finalizar liberan el observador', () => {
  const provider = fakeProvider()
  const received = []
  const unsubscribe = subscribePosition(p => received.push(p))
  startTracking({ provider })
  provider.fix(fix(0))

  pauseTracking()
  assert.equal(getTrackingState().status, 'paused')
  assert.equal(provider.stopped, 1)
  provider.fix(fix(10))                                 // llega tarde, ya en pausa
  assert.equal(received.length, 1)

  resumeTracking()
  assert.equal(provider.watches, 2)
  provider.fix(fix(20))
  assert.equal(received.length, 2)

  stopTracking()
  assert.equal(getTrackingState().status, 'idle')
  assert.equal(provider.stopped, 2)
  unsubscribe()
})

test('sin permiso se detiene y reporta el error', () => {
  const provider = fakeProvider()
  startTracking({ provider })
  provider.fail({ code: 1 })
  assert.deepEqual([getTrackingState().status, getTrackingState().error], ['idle', 'permission_denied'])
  assert.equal(provider.stopped, 1)
})

test('sin lecturas durante el tiempo límite marca la señal como perdida', async () => {
  startTracking({ provider: fakeProvider(), signalTimeoutMs: 30 })
  await new Promise(resolve => setTimeout(resolve, 100))
  assert.equal(getTrackingState().signal, 'lost')
  stopTracking()
})
