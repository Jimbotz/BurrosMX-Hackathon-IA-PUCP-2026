import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { batteryForecast, batteryNotice, overdue, returnPlan } from '../../senderismo_web/tracking/vuelta.mjs'

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url)))
const laguna = read('../../senderismo_web/rutas.json').find(route => route.id === 'laguna69')
const access = read('../../senderismo_web/acceso.json').rutas.laguna69
const start = new Date('2026-12-06T13:45:00Z')
const min = 60_000

test('plan de salida: vuelta prevista según ritmo y si se empieza lejos de la A', () => {
  const atStart = returnPlan({ route: laguna, access, startedAt: start })
  // 3 h 45 de subida + 30 min de descanso + 2 h 50 de bajada.
  assert.equal(atStart.plan.total_min, 225 + 30 + 170)
  assert.equal(Date.parse(atStart.expected_return_at), start.getTime() + 425 * min)
  assert.equal(atStart.plan.ritmo, 'normal')
  assert.ok(returnPlan({ route: laguna, access, startedAt: start, pace: 'tranquilo' }).plan.total_min > 425)
  // Desde Huaraz se suma la van de ida.
  assert.equal(returnPlan({ route: laguna, access, startedAt: start, distanceToStartM: 80_000 }).plan.traslado_min, 255)
})

test('batería: ritmo de descarga, aviso solo si no alcanza para volver y sin repetirlo', () => {
  const t0 = start.getTime()
  const slow = [0, 10, 20].map((m, i) => ({ t: t0 + m * min, percent: 50 - i }))   // 6 %/h
  assert.equal(Math.round(batteryForecast(slow, t0 + 20 * min).perHour), 6)
  const fast = [0, 1, 2, 3].map(i => ({ t: t0 + i * 6_000, percent: 40 - i }))     // 3 puntos en 18 s
  const forecast = batteryForecast(fast, t0 + 20_000)
  assert.ok(forecast.emptyAt < t0 + 10 * min)
  assert.equal(batteryForecast([{ t: t0, percent: 20 }, { t: t0 + min, percent: 21 }, { t: t0 + 2 * min, percent: 22 }]), null)   // cargando
  const back = new Date(t0 + 6 * 60 * min).toISOString()
  const notice = batteryNotice(forecast, back)
  assert.equal(notice, new Date(forecast.emptyAt).toISOString())
  assert.equal(batteryNotice(forecast, back, notice), null)                        // ya avisado
  assert.equal(batteryNotice(batteryForecast(slow, t0 + 20 * min), back), null)     // alcanza para volver
})

test('vencida: misma regla que public.is_overdue', () => {
  const now = start.getTime()
  const base = { status: 'active', expected_return_at: new Date(now - 30 * min).toISOString() }
  assert.equal(overdue(base, now), null)                                            // dentro del margen de 1 h
  assert.equal(overdue({ ...base, expected_return_at: new Date(now - 90 * min).toISOString() }, now).reason, 'vuelta')
  assert.equal(overdue({ ...base, status: 'finished', expected_return_at: new Date(now - 90 * min).toISOString() }, now), null)
  const warned = { ...base, expected_return_at: new Date(now + 3 * 60 * min).toISOString(), expected_contact_at: new Date(now - 2 * 60 * min).toISOString() }
  assert.equal(overdue({ ...warned, last_contact_at: new Date(now - 3 * 60 * min).toISOString() }, now).reason, 'contacto')
  assert.equal(overdue({ ...warned, last_contact_at: new Date(now - 10 * min).toISOString() }, now), null)   // volvió a dar señales
})
