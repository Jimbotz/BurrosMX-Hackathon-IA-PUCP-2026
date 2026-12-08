// node --test "app/tests/tracking/*.test.mjs"
import test from 'node:test'
import assert from 'node:assert/strict'
import { metres } from '../../senderismo_web/trazado.mjs'
import { createNavigation, distanceToTrack, bearing, compass } from '../../senderismo_web/tracking/navigation.mjs'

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
  const warned = nav.update(at(east(70), LAT))
  assert.equal(warned.deviation, 'warning')
  assert.equal(warned.deviatedSince, nav.positions().at(-1).recorded_at)
  assert.equal(nav.update(at(LON, LAT)).deviation, 'warning')       // una lectura de vuelta no basta
  const back = nav.update(at(LON, LAT))
  assert.deepEqual([back.deviation, back.deviatedSince], ['none', null])  // dos lecturas: de vuelta en el sendero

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

test('progreso en la ruta y rumbo para volver', () => {
  const nav = createNavigation({ route })
  const total = metres(route[0], route[1])
  const s = nav.update(at(east(70), LAT))                           // a la mitad, 70 m al este
  assert.ok(Math.abs(s.routeLengthM - total) < 0.01)
  assert.ok(Math.abs(s.alongM - total / 2) < 2)
  assert.ok(Math.abs(s.alongM + s.remainingM - total) < 0.01)
  assert.ok(Math.abs(s.backToRoute.bearingDeg - 270) < 1)
  assert.equal(compass(s.backToRoute.bearingDeg), 'oeste')
  assert.ok(Math.abs(s.backToRoute.point[1] - LAT) < 1e-6)

  assert.equal(compass(bearing([LON, -9.0], [LON, -8.9])), 'norte')
  assert.equal(compass(bearing([LON, LAT], [LON + 0.01, LAT - 0.01])), 'sureste')
  assert.deepEqual([createNavigation().update(at(LON, LAT)).backToRoute, createNavigation().getStatus().alongM], [null, null])
})

test('setRoute: cambia el sendero de referencia sin perder lo recorrido', () => {
  const nav = createNavigation({ route })
  const fix = (lon, lat, k) => ({ longitude: lon, latitude: lat, accuracy_m: 5, recorded_at: `2026-12-08T15:0${k}:00Z` })
  for (let k = 0; k < 4; k++) nav.update(fix(-77.59, -9.005, k))   // ~1,1 km al este: alerta
  assert.equal(nav.getStatus().deviation, 'alert')
  nav.setRoute([[-77.59, -9.0], [-77.59, -9.01]])
  assert.equal(nav.getStatus().deviation, 'none')
  const s = nav.update(fix(-77.59, -9.006, 5))
  assert.equal(s.deviation, 'none')
  assert.ok(s.distanceM > 100 && Math.abs(s.alongM - 667) < 5, 'conserva la distancia y mide el avance en el nuevo sendero')
})
