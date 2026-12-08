import assert from 'node:assert/strict'
import {test} from 'node:test'
import {analyzeWindows, horizon} from './operational-windows.mjs'
import {captureEvaluation, createReport, reportEvaluationSelection} from './report.mjs'
import {buildSearchPlan, REGION} from './search-geometry.mjs'

const now = new Date('2026-12-02T12:35:00Z')
const plan = buildSearchPlan([[-77.8, -9.7], [-77.5, -9.7], [-77.5, -9.4], [-77.8, -9.4]], 2)
const mission = {id: 'mission-1', title: 'Simulacro', updated_at: now.toISOString(), search_plan: plan}
const sector = plan.sectors[0]
const profile = {id: 'profile-1', name: 'Brigada', type: 'ground', tmin: -10, tmax: 35, humidity: 100, wind: 30}
const input = {mission, sector, profile, now}
const times = horizon('demo', now).slice(0, 2)
const demo = await analyzeWindows({sector, profile, mode: 'demo', times, region: REGION})

test('permite informe sin equipo, posición, área ni meteo', () => {
  const report = createReport({mission: {...mission, search_plan: null}, now, snapshot: null})
  assert.equal(report.last_known_position, null)
  assert.equal(report.search_area, null)
  assert.equal(report.equipment, null)
  assert.deepEqual(report.sectors.features, [])
  assert.equal(report.weather.status, 'none')
  assert.equal(reportEvaluationSelection(null), null)
})

test('incluye estadísticas y metadatos sintéticos del contexto exacto', () => {
  captureEvaluation({mission, sector, profile, mode: 'demo', times, data: demo}, now)
  assert.equal(reportEvaluationSelection(mission).equipment_id, profile.id)
  const report = createReport(input)
  assert.equal(report.weather.status, 'included')
  assert.equal(report.weather.mode, 'demo')
  assert.equal(report.weather.evaluated_at, now.toISOString())
  assert.equal(report.sectors.features.length, plan.sectors.length)
  const temperature = report.weather.rows.ia[0].fields.temperature_c
  assert.ok(temperature.stats.valid_pct > 99)
  assert.ok(!Object.hasOwn(temperature, 'values'))
  report.weather.rows.ia[0].state = 'mutated'
  assert.notEqual(createReport(input).weather.rows.ia[0].state, 'mutated')
})

test('descarta otra misión, otro sector o una edición de geometría o límites', () => {
  captureEvaluation({mission, sector, profile, mode: 'demo', times, data: demo}, now)
  const movedPlan = structuredClone(plan)
  movedPlan.sectors[0].geometry.coordinates[0][0][0] += 0.01
  for (const changed of [
    {mission: {...mission, id: 'mission-2'}},
    {mission: {...mission, updated_at: '2026-12-03T12:00Z'}},
    {mission: {...mission, search_plan: movedPlan}},
    {sector: plan.sectors[1]},
    {profile: {...profile, wind: 10}}
  ]) {
    assert.deepEqual(createReport({...input, ...changed}).weather, {status: 'different-context'})
  }
})

test('omite pronóstico obsoleto o consulta fallida sin sustituirlo por demo', () => {
  captureEvaluation({mission, sector, profile, mode: 'vivo', times, data: demo}, now)
  assert.deepEqual(createReport({...input, now: new Date('2026-12-02T13:00:00Z')}).weather, {status: 'stale'})
  captureEvaluation({mission, sector, profile, mode: 'historico', times, data: {...demo, unavailable: true}}, now)
  const weather = createReport(input).weather
  assert.equal(weather.status, 'unavailable')
  assert.equal(weather.mode, 'historico')
  assert.ok(!Object.hasOwn(weather, 'rows'))
})
