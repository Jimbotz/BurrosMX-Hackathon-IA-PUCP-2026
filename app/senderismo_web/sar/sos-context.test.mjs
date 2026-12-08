import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { contextLines, infoLines, missionFromAlert, missionTitle, nearestAccess, routeLines, searchArea, searchRoute, trailContext, worstStretch } from './sos-context.mjs'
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
  const person = { id: '40000000-0000-0000-0000-000000000001', name: 'Ana Quispe' }
  const lead = { id: '40000000-0000-0000-0000-000000000002', name: 'Luis Ramos' }
  const mission = missionFromAlert({ incident, expedition, route: laguna, position: point, lines, person, lead })
  assert.equal(mission.type, 'missing')
  assert.equal(mission.route_id, 'laguna69')
  assert.equal(mission.title, 'Ana Quispe · Laguna 69 · a cargo de Luis Ramos')
  assert.deepEqual([mission.subject_user_id, mission.subject_name, mission.assigned_to, mission.assigned_name], [person.id, 'Ana Quispe', lead.id, 'Luis Ramos'])
  assert.ok(mission.description.startsWith('Motivo: Me perdí.') && mission.description.length <= 500)
  assert.deepEqual(normalizeMission(mission).incident_id, incident.id)             // la acepta el almacén
  const plan = buildSearchPlan(searchArea(point, laguna), 3)
  assert.ok(plan.sectors.length >= 4)
  assert.equal(missionFromAlert({ expedition, route: laguna }).type, 'missing')     // excursión vencida
  assert.equal(missionFromAlert({ incident: { ...incident, reason: 'Lesión' } }).type, 'injured')
})

test('ruta real: el rescate busca en el sendero que tomó, no en el que eligió', () => {
  const find = id => route(id) ?? null
  const directo = route('churup'), mirador = route('churup-mirador')
  const member = { route_status: 'on_other', current_route_id: 'churup-mirador', route_status_since: '2026-12-08T15:42:00Z',
    route_log: [{ t: '2026-12-08T15:05:00Z', status: 'on_planned', route: 'churup' }, { t: '2026-12-08T15:42:00Z', status: 'on_other', route: 'churup-mirador' }] }
  assert.equal(searchRoute(member, directo, find), mirador)
  assert.equal(searchRoute({ ...member, route_status: 'approach' }, directo, find), directo, 'camino al inicio: la elegida')
  assert.equal(searchRoute(null, directo, find), directo, 'sin dato del teléfono: la elegida')
  const lines = routeLines(member, directo, find)
  assert.equal(lines[0], 'Tomó otra ruta desde las 10:42: Laguna Churup · Por el mirador. Había elegido Laguna Churup · Sendero directo')
  assert.equal(lines[1], 'Cambios: 10:05 en la ruta elegida → 10:42 otra ruta (Laguna Churup · Por el mirador)')
  assert.match(routeLines({ ...member, route_status: 'off_trail', route_log: [] }, directo, find)[0], /^Fuera de los senderos conocidos desde las 10:42\. Último sendero: Laguna Churup · Por el mirador$/)
  assert.deepEqual(routeLines(null, directo, find), [])
  const all = contextLines({ route: mirador, planned: directo, member, find })
  assert.deepEqual(all.slice(0, 2), ['Ruta: Laguna Churup · Por el mirador', lines[0]])
})

test('misión centrada en una persona: nombre por defecto y ficha para el rescate', () => {
  assert.equal(missionTitle({}), 'Persona sin identificar · sin ruta · a cargo de sin asignar')
  assert.ok(missionTitle({ person: 'x'.repeat(90), route: route('churup'), lead: 'Luis' }).length <= 100)
  const owner = '40000000-0000-0000-0000-000000000003'
  assert.equal(missionFromAlert({ expedition: { id: '30000000-0000-0000-0000-000000000002', owner_id: owner } }).subject_user_id, owner,
    'excursión vencida: se busca a su dueño')
  assert.deepEqual(infoLines(null), ['Sin ficha para el rescate.'])
  assert.deepEqual(infoLines({ phone: '999 111 222', emergency_contact_name: 'Rosa', emergency_contact_phone: '999 333 444',
    blood_type: 'O+', experience: 'first', medical_notes: 'Alergia a la penicilina' }),
  ['Teléfono: 999 111 222', 'Contacto de emergencia: Rosa, 999 333 444', 'Sangre O+ · primera vez en montaña', 'Salud: Alergia a la penicilina'])
  assert.deepEqual(infoLines({ blood_type: null }), [], 'ficha vacía: sin líneas')
})
