import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { contextLines, missionFromAlert, nearestAccess, searchArea, trailContext, worstStretch } from './sos-context.mjs'
import { buildSearchPlan } from './search-geometry.mjs'
import { normalizeMission } from './mission-store.mjs'
import { pointAt } from '../acceso.mjs'

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url)))
const routes = read('../rutas.json'), access = read('../acceso.json').rutas, roads = read('../caminos.json').rutas
const route = id => routes.find(item => item.id === id)

test('posición respecto del sendero: avance y desvío', () => {
  const laguna = route('laguna69')
  const middle = trailContext(pointAt(laguna.track, .5), laguna)
  assert.equal(middle.onTrail, true)
  assert.ok(Math.abs(middle.alongM - middle.totalM / 2) < 50)
  const [lon, lat] = pointAt(laguna.track, .5)
  const off = trailContext([lon + .002, lat], laguna)                   // ~220 m al este
  assert.equal(off.onTrail, false)
  assert.ok(off.offM > 100 && off.offM < 260)
})

test('acceso en vehículo más cercano: inicio A o carretera de acceso', () => {
  const laguna = route('laguna69'), wilca = route('wilcacocha')
  assert.equal(nearestAccess(pointAt(laguna.track, .9), laguna, access.laguna69, roads.laguna69).name, 'Cebollapampa')
  const onRoad = pointAt(roads.wilcacocha[0][0].coords, .5)
  const near = nearestAccess(onRoad, wilca, access.wilcacocha, roads.wilcacocha)
  assert.equal(near.name, 'carretera hacia Puente Santa Cruz')
  assert.ok(near.distanceM < 5)
})

test('tramo más expuesto según el modelo', () => {
  const horas = ['2026-12-06T08:00-05:00', '2026-12-06T09:00-05:00']
  const data = { meta: { horas }, puntos: [[0, 0, 3900, 0], [0, 0, 4500, 3000]], celdas: [[45, 16], [46, 15]],
    ia: [[[10, 50, 1, 0], [2, 50, 5, 0]], [[12, 50, 1, 0], [1, 50, 4, 0]]] }
  const worst = worstStretch(data, Date.parse(horas[0]))
  assert.deepEqual([worst.km, worst.cell, worst.cold], [3, [46, 15], 1])
  assert.equal(worstStretch(data, Date.parse('2026-12-07T08:00-05:00')), null)     // ventana ya pasó
})

test('misión desde un SOS: tipo, vínculos, descripción y zona de búsqueda válida', () => {
  const laguna = route('laguna69')
  const point = pointAt(laguna.track, .6)
  const incident = { id: '20000000-0000-0000-0000-000000000001', expedition_id: '30000000-0000-0000-0000-000000000001', reason: 'Me perdí' }
  const expedition = { id: incident.expedition_id, route_id: 'laguna69', plan: { ritmo: 'normal', inicio: '2026-12-06T13:45:00Z' },
    expected_return_at: '2026-12-06T20:50:00Z' }
  const lines = contextLines({ route: laguna, trail: trailContext(point, laguna), access: nearestAccess(point, laguna, access.laguna69, roads.laguna69), expedition })
  assert.ok(lines.some(line => line.startsWith('Plan: ritmo normal')))
  const mission = missionFromAlert({ incident, expedition, route: laguna, position: point, lines, now: new Date('2026-12-06T19:10:00Z') })
  assert.equal(mission.type, 'missing')
  assert.equal(mission.route_id, 'laguna69')
  assert.match(mission.title, /^SOS · Laguna 69 · 14:10$/)
  assert.ok(mission.description.startsWith('Motivo: Me perdí.') && mission.description.length <= 500)
  assert.deepEqual(normalizeMission(mission).incident_id, incident.id)             // la acepta el almacén
  const plan = buildSearchPlan(searchArea(point, laguna), 3)
  assert.ok(plan.sectors.length >= 4)
  assert.equal(missionFromAlert({ expedition, route: laguna }).type, 'missing')     // excursión vencida
  assert.equal(missionFromAlert({ incident: { ...incident, reason: 'Lesión' } }).type, 'injured')
})
