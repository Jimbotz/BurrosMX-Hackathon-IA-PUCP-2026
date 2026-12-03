import { test } from 'node:test'
import assert from 'node:assert/strict'
import { forecastAt, summarize } from '../../senderismo_web/services/weather.mjs'

import fixture from './fixtures/meteo-puntos.json' with { type: 'json' }

const huaraz = () => structuredClone(fixture)

test('resume el modelo de 3 km: ahora, mínima y viento máximo', () => {
  const f = summarize(huaraz())
  assert.equal(f.source, 'ia')
  assert.equal(f.hours, 2)
  assert.equal(f.cellElevationM, 3187.2)
  assert.deepEqual(f.now, { time: '2026-12-02T21:00:00Z', temperatureC: 17.01, humidityPct: 40.57, windKmh: 5.98 * 3.6 })
  assert.equal(f.coldest.time, '2026-12-02T22:00:00Z')
  assert.equal(f.windiest.windKmh, 6.42 * 3.6)
})

test('fuera de la zona del modelo usa el GFS; fuera de ambos no hay datos', () => {
  const outside = huaraz()
  Object.assign(outside.points[0], { coverage: { ia: false, gfs: true }, cells: { ia: null, gfs: {} } })
  outside.points[0].series.forEach(s => { s.ia = null })
  const f = summarize(outside)
  assert.equal(f.source, 'gfs')
  assert.equal(f.now.temperatureC, 14.7)
  assert.equal(f.cellElevationM, null)

  const none = huaraz()
  Object.assign(none.points[0], { coverage: { ia: false, gfs: false }, warnings: [{ code: 'outside_model_domain', message: 'Fuera.' }] })
  assert.deepEqual(summarize(none), { source: null, notice: null, warnings: ['Fuera.'] })
})

test('envía el punto a /api/meteo/puntos y traduce los errores', async () => {
  let sent
  const ok = async (url, init) => { sent = { url, body: JSON.parse(init.body) }; return { ok: true, json: async () => huaraz() } }
  await forecastAt({ latitude: -9.53, longitude: -77.53 }, 6, ok)
  assert.equal(sent.url, '/api/meteo/puntos')
  assert.deepEqual(sent.body, { mode: 'vivo', forecast_hours: 6, points: [{ id: 'p', latitude: -9.53, longitude: -77.53 }] })

  const down = async () => ({ ok: false, status: 503, json: async () => ({ error: 'El proveedor meteorológico no responde.' }) })
  await assert.rejects(forecastAt({ latitude: 0, longitude: 0 }, 6, down), /proveedor meteorológico no responde/)
  // Servidor sin la API (p. ej. app/tests/serve.mjs): 404 en texto, no JSON.
  const missing = async () => ({ ok: false, status: 404, json: async () => { throw new SyntaxError('no es JSON') } })
  await assert.rejects(forecastAt({ latitude: 0, longitude: 0 }, 6, missing), /no está disponible/)
})
