// node --test "app/tests/tracking/*.test.mjs"
import test from 'node:test'
import assert from 'node:assert/strict'
import { metres } from '../../senderismo_web/trazado.mjs'
import { createNavigation, distanceToTrack } from '../../senderismo_web/tracking/navigation.mjs'

// Sendero recto hacia el sur por el meridiano -77.6, ~1,1 km.
const route = [[-77.6, -9.0], [-77.6, -9.01]]
const LON = -77.6, LAT = -9.005
const east = m => LON + m / metres([LON, LAT], [LON + 1, LAT])  // longitud a m metros al este

const T0 = Date.parse('2026-12-01T19:00:00Z')
let clock = 0
const at = (lon, lat, accuracy = 10) => ({
  id: crypto.randomUUID(), latitude: lat, longitude: lon, accuracy_m: accuracy,
  recorded_at: new Date(T0 + (clock += 10) * 1000).toISOString(),
})

test('distancia al segmento más cercano', () => {
  assert.ok(Math.abs(distanceToTrack([east(70), LAT], route) - 70) < 0.5)
  assert.ok(distanceToTrack([LON, LAT], route) < 1e-6)
  // Más allá del extremo, mide al punto final.
  const beyond = [LON, -9.011]
  assert.ok(Math.abs(distanceToTrack(beyond, route) - metres(beyond, route[1])) < 0.5)
})

test('la desviación se confirma con tres lecturas y descuenta la precisión', () => {
  const nav = createNavigation({ route })
  assert.equal(nav.update(at(east(70), LAT)).deviation, 'none')
  assert.equal(nav.update(at(east(70), LAT)).deviation, 'none')
  assert.equal(nav.update(at(east(70), LAT)).deviation, 'warning')
  assert.equal(nav.update(at(LON, LAT)).deviation, 'none')          // vuelve al sendero

  for (let i = 0; i < 3; i++) nav.update(at(east(120), LAT))
  assert.equal(nav.getStatus().deviation, 'alert')

  const fuzzy = createNavigation({ route })
  for (let i = 0; i < 3; i++) fuzzy.update(at(east(70), LAT, 40))   // 70 m con ±40 m: no concluyente
  assert.equal(fuzzy.getStatus().deviation, 'none')
  assert.ok(Math.abs(fuzzy.getStatus().offRouteM - 70) < 0.5)

  const strict = createNavigation({ route, warnM: 20, confirmReadings: 1 })
  assert.equal(strict.update(at(east(40), LAT)).deviation, 'warning')
})

test('distancia y tiempo excluyen pausas; exporta GeoJSON y ruta', () => {
  const nav = createNavigation()
  const a = at(LON, -9.0), b = at(LON, -9.001)
  nav.update(a); nav.update(b)
  nav.update(b)                                                     // repetida
  clock += 3600                                                     // pausa de una hora
  nav.startSegment()
  nav.update(at(LON, -9.002)); nav.update(at(LON, -9.003))

  const step = metres([LON, -9.0], [LON, -9.001])
  const { distanceM, elapsedS, offRouteM } = nav.getStatus()
  assert.ok(Math.abs(distanceM - 2 * step) < 0.01)                  // no cuenta el salto b→c
  assert.equal(elapsedS, 20)
  assert.equal(offRouteM, null)
  assert.equal(nav.positions().length, 4)

  const geo = nav.toGeoJSON('Prueba')
  assert.equal(geo.geometry.coordinates.length, 2)
  assert.deepEqual(geo.geometry.coordinates[0][0], [LON, -9.0])     // [lon, lat]
  assert.equal(geo.properties.started_at, a.recorded_at)

  const saved = nav.toRoute('Nueva')
  assert.equal(saved.track.length, 4)
  assert.equal(saved.distance, Math.round(2 * step / 100) / 10)
})
