// node --test "app/tests/tracking/*.test.mjs"
import test from 'node:test'
import assert from 'node:assert/strict'
import { createRouteMatcher } from '../../senderismo_web/tracking/ruta-real.mjs'

// Dos variantes que comparten el primer tramo (sur por el meridiano -77.6) y se separan en -9.01:
// «directo» sigue al sur, «mirador» gira al este. «otro» es un destino lejano.
const routes = [
  { id: 'directo', track: [[-77.6, -9.0], [-77.6, -9.01], [-77.6, -9.02]] },
  { id: 'mirador', track: [[-77.6, -9.0], [-77.6, -9.01], [-77.59, -9.01]] },
  { id: 'otro', track: [[-77.3, -9.5], [-77.3, -9.51]] },
]
let minute = 0
const at = (lon, lat) => ({ longitude: lon, latitude: lat, accuracy_m: 8, recorded_at: new Date(Date.UTC(2026, 11, 8, 15, minute++)).toISOString() })
const walk = (matcher, lon, lat, times = 3) => Array.from({ length: times }, () => matcher.update(at(lon, lat))).at(-1)

test('camino al inicio hasta pisar un sendero; en el tramo compartido cuenta la ruta elegida', () => {
  const m = createRouteMatcher({ routes, plannedId: 'directo' })
  assert.equal(walk(m, -77.53, -9.53).status, 'approach', 'en Huaraz todavía no es un desvío')
  const s = walk(m, -77.6, -9.005)
  assert.deepEqual([s.status, s.routeId, s.changed], ['on_planned', 'directo', true])
  assert.equal(walk(m, -77.6, -9.006).changed, false, 'sin cambios no se repite')
})

test('toma otra variante: se confirma tras 3 lecturas y queda en el registro', () => {
  const m = createRouteMatcher({ routes, plannedId: 'directo' })
  walk(m, -77.6, -9.005)
  m.update(at(-77.594, -9.01))
  assert.equal(m.update(at(-77.594, -9.01)).changed, false, 'dos lecturas no bastan')
  const s = m.update(at(-77.594, -9.01))
  assert.deepEqual([s.status, s.routeId, s.changed], ['on_other', 'mirador', true])
  assert.deepEqual(s.log.map(e => e.status), ['on_planned', 'on_other'])
  assert.equal(walk(m, -77.6, -9.005).status, 'on_planned', 'al volver al tramo compartido, otra vez la elegida')
})

test('fuera de todos los senderos guarda el último que pisó; sin ruta elegida, cualquier sendero es «otra»', () => {
  const m = createRouteMatcher({ routes, plannedId: 'directo' })
  walk(m, -77.6, -9.005)
  const off = walk(m, -77.58, -9.005)
  assert.deepEqual([off.status, off.routeId], ['off_trail', 'directo'])
  const free = createRouteMatcher({ routes })
  assert.deepEqual([walk(free, -77.3, -9.505).status, free.get().routeId], ['on_other', 'otro'])
})

test('la imprecisión del GPS amplía el margen, con tope', () => {
  const m = createRouteMatcher({ routes, plannedId: 'otro' })
  const far = lat => Array.from({ length: 3 }, () => m.update({ ...at(-77.3, lat), accuracy_m: 500 })).at(-1)
  assert.equal(far(-9.4993).status, 'on_planned', '~80 m: dentro de 60 + 25')
  assert.equal(far(-9.4985).status, 'off_trail', '~170 m: fuera aunque el GPS diga ±500 m')
})
