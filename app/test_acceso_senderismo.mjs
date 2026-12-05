import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { clock, dayPlan, din, dur, walkTimes } from './senderismo_web/acceso.mjs'

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url)))
const routes = read('./senderismo_web/rutas.json')
const access = read('./senderismo_web/acceso.json')
const route = id => routes.find(item => item.id === id)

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
