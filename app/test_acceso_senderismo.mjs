import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { accessRoads, clock, dayPlan, din, dur, startWindow, walkTimes } from './senderismo_web/acceso.mjs'

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url)))
const routes = read('./senderismo_web/rutas.json')
const access = read('./senderismo_web/acceso.json')
const route = id => routes.find(item => item.id === id)
const roads = read('./senderismo_web/caminos.json')

test('DIN 33466: el mayor tiempo más la mitad del menor', () => {
  assert.equal(din(4, 0, 0), 60)
  assert.equal(din(0, 300, 0), 60)
  assert.equal(din(4, 300, 0), 90)
  assert.equal(din(0, 0, 500), 60)
})

test('cada destino tiene acceso válido', () => {
  const modes = new Set(['combi', 'bus', 'colectivo', 'taxi', 'agencia', 'pie'])
  for (const { areaId } of routes) {
    const info = access.rutas[areaId]
    assert.ok(info, `falta acceso para ${areaId}`)
    assert.ok(['abierta', 'agencia', 'cerrada'].includes(info.estado), areaId)
    assert.ok(info.inicio && info.enlaces.length, areaId)
    if (info.estado !== 'abierta') assert.ok(info.aviso?.enlace?.url, `${areaId} necesita aviso`)
    if (info.estado === 'cerrada') {
      assert.ok(info.historial.length, areaId)
      continue
    }
    assert.match(info.limite, /^\d{1,2}:\d{2}$/)
    for (const option of info.opciones) {
      assert.match(option.salida, /^\d{2}:\d{2}$/)
      for (const leg of [...option.ida, ...option.vuelta]) {
        assert.ok(modes.has(leg.modo), `${areaId}: modo ${leg.modo}`)
        assert.ok(leg.min > 0 && leg.a && leg.texto, areaId)
      }
    }
  }
})

test('Laguna 69: día a ritmo normal y aviso a ritmo tranquilo', () => {
  const laguna = route('laguna69')
  const walk = walkTimes(laguna)
  assert.equal(Math.round(walk.km * 10) / 10, 6.7)
  assert.equal(dur(walk.up), '3 h 45 min')
  const plan = dayPlan(access.rutas.laguna69, access.rutas.laguna69.opciones[0], walk)
  assert.equal(clock(plan.atStart), '8:45')
  assert.equal(clock(plan.atEnd), '12:30')
  assert.equal(plan.late, false)
  const slow = dayPlan(access.rutas.laguna69, access.rutas.laguna69.opciones[0], walkTimes(laguna, 1.3))
  assert.equal(slow.late, true)
})

test('guía con GPS sobre el camino real a Wilcacocha', async () => {
  const { guide, pointAt } = await import('./senderismo_web/acceso.mjs')
  const roads = read('./senderismo_web/caminos.json')
  const wilca = route('wilcacocha'), option = access.rutas.wilcacocha.opciones[0], legs = roads.rutas.wilcacocha[0]
  const at = fraction => guide(pointAt(legs[0].coords, fraction), wilca, option, legs)
  assert.equal(at(0).kind, 'paradero')
  const middle = at(.5)
  assert.equal(middle.kind, 'camino')
  assert.equal(middle.alight, false)
  assert.ok(Math.abs(middle.left - legs[0].metros / 2) < 300, `faltan ${middle.left} m`)
  const close = at(.95)
  assert.equal(close.kind, 'camino')
  assert.equal(close.alight, true)
  assert.equal(guide(wilca.track[0], wilca, option, legs).kind, 'inicio')
  const plaza = guide([-77.52894, -9.52999], wilca, option, legs)
  assert.equal(plaza.kind, 'ciudad')
  assert.ok(plaza.toStop > 100 && plaza.toStop < 1000)
  assert.equal(guide([-99.1332, 19.4326], wilca, option, legs).kind, 'lejos')
})

test('variantes: el modelo solo elige si cruzan celdas distintas y la diferencia llega a 0.5', async () => {
  const { variantVerdict } = await import('./senderismo_web/plan.mjs')
  const option = (id, exposure) => ({ route: { id }, exposure })
  const same = variantVerdict(option('a', 3.2), option('b', 3.4), { a: [[28, 22], [29, 22]], b: [[29, 22], [28, 22]] })
  assert.equal(same.same, true)
  assert.equal(same.tie, true)
  const cells = { a: [[25, 18], [25, 19]], b: [[25, 19], [24, 19]] }
  const close = variantVerdict(option('a', 2.0), option('b', 2.3), cells)
  assert.deepEqual([close.same, close.tie, close.onlyWorst], [false, true, ['24,19']])
  assert.equal(variantVerdict(option('a', 2.0), option('b', 2.9), cells).tie, false)
  assert.equal(variantVerdict(option('a', 2.0), option('b', 2.9), {}), null)
})

test('caminos de acceso del mapa: cada tramo con su modo, carretera o a pie', () => {
  const lines = accessRoads(access.rutas, roads.rutas)
  const kinds = id => lines.filter(line => line.areaId === id).map(line => line.kind)
  assert.deepEqual(kinds('churup'), ['vehiculo', 'vehiculo', 'pie'], 'colectivo directo; combi a Llupa y caminata a Pitec')
  assert.deepEqual(kinds('paron'), [], 'cerrada: sin camino')
  assert.ok(lines.every(line => line.coords.length > 1))
  assert.deepEqual(accessRoads({}, roads.rutas), [], 'sin modo conocido no se dibuja')
})

test('ventana de salida: llegada más temprana con el transporte y hora límite en el destino', () => {
  assert.deepEqual(startWindow(access.rutas.laguna69), { earliest: 8 * 60 + 45, turn: 12 * 60 + 30 })  // agencia 04:30 + 4 h 15
  assert.equal(startWindow(access.rutas.churup).earliest, 8 * 60 + 35)                                 // colectivo 07:45 + 50 min
  assert.deepEqual(startWindow(access.rutas.paron), {})                                                // cerrada: sin opciones
  assert.deepEqual(startWindow(undefined), {})
})
