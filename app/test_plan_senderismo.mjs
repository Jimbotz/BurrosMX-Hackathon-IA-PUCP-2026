import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { afternoonHours, compareDepartures, compareRoutes, gfsContrast } from './senderismo_web/plan.mjs'
import { exportGpx, trailNetwork } from './senderismo_web/trazado.mjs'

const date = '2024-07-15'
const data = {
  meta: {
    modo: 'historico',
    horas: Array.from({ length: 24 }, (_, hour) => `${date}T${String(hour).padStart(2, '0')}:00-05:00`)
  },
  puntos: [[-77.61, -9.05, 3900, 0], [-77.61, -9.01, 4600, 6500]],
  ia: Array.from({ length: 24 }, (_, hour) => [[hour, 50, 3, 4], [hour - 4, 75, 0, 5]]),
  gfs: Array.from({ length: 24 }, (_, hour) => [[hour, 60, 1, 1], [hour, 60, 1, 1]])
}

test('recorre el sendero de ida y vuelta y compara los campos a la hora de paso', () => {
  const plans = compareDepartures(data, 360, date)
  assert.equal(plans.length, 6)
  const [first] = plans
  assert.deepEqual(first.steps.map(step => step.point[3]), [0, 6500, 0])
  assert(Math.abs(first.steps[1].ia.temp - 5.3) < 1e-9)
  assert(Math.abs(first.steps[1].gfs.temp - 9.3) < 1e-9)
  assert.equal(first.wind, 18)
  assert.equal(first.end - Date.parse(first.hour), 6 * 3_600_000)
  assert.equal(plans.at(-1).hour.slice(11, 16), '11:00')
})

test('omite horas pasadas en vivo y recorridos fuera de la ventana disponible', () => {
  const live = { ...data, meta: { ...data.meta, modo: 'vivo' } }
  const plans = compareDepartures(live, 360, date, Date.parse(`${date}T09:01:00-05:00`))
  assert.equal(plans[0].hour.slice(11, 16), '10:00')
  assert.deepEqual(compareDepartures(data, 12 * 60, date), [])
  assert.deepEqual(compareDepartures(data, 90, '2024-07-16'), [])
})

test('ordena cada ruta en su mejor ventana y separa los recorridos sin horario', () => {
  const warmer = { ...data, ia: data.ia.map(points => points.map(([t, ...weather]) => [t + 5, ...weather])) }
  const { ranked, unavailable } = compareRoutes([
    { route: { id: 'larga', minutes: 720 }, data },
    { route: { id: 'fria', minutes: 360 }, data },
    { route: { id: 'templada', minutes: 180 }, data: warmer }
  ], date)
  assert.deepEqual(ranked.map(item => item.route.id), ['templada', 'fria'])
  assert.deepEqual(unavailable.map(item => item.id), ['larga'])

  const live = { ...data, meta: { ...data.meta, modo: 'vivo' } }
  const late = compareRoutes([{ route: { id: 'fria', minutes: 360 }, data: live }],
    date, Date.parse(`${date}T16:00:00-05:00`))
  assert.equal(late.ranked.length, 0)
  assert.equal(late.unavailable.length, 1)
})

test('compara con el GFS cuando se pide y dice qué recomendaría sin el modelo', () => {
  // Misma hora y viento en ambas fuentes; solo cambia la temperatura.
  const field = shift => Array.from({ length: 24 }, (_, hour) => [[hour + shift, 50, 1, 1], [hour + shift, 50, 1, 1]])
  const cumbre = { ...data, ia: field(-10), gfs: field(10) } // GFS la ve templada; el modelo, fría
  const valle = { ...data, ia: field(2), gfs: field(0) }
  assert.equal(compareDepartures(cumbre, 360, date, 0, 'gfs')[0].cold, 16)
  assert.equal(compareDepartures(cumbre, 360, date)[0].cold, -4)

  const entries = [{ route: { id: 'cumbre', minutes: 360 }, data: cumbre }, { route: { id: 'valle', minutes: 360 }, data: valle }]
  const c = gfsContrast(entries, date)
  assert.equal(c.pick.route.id, 'cumbre')
  assert.equal(c.best.route.id, 'valle')
  assert.equal(c.sameRoute, false)
  assert.deepEqual([c.rank, c.total], [2, 2])
  assert.equal(c.cold.gfs - c.cold.model, 20)

  const agree = gfsContrast([{ route: { id: 'valle', minutes: 360 }, data: { ...valle, gfs: valle.ia } },
    { route: { id: 'fria', minutes: 360 }, data: { ...valle, ia: field(-5), gfs: field(-5) } }], date)
  assert.equal(agree.sameHour, true)
  assert.equal(gfsContrast([entries[0]], date), null)
})

test('las variantes publicadas tienen geometrías distintas y los mismos extremos', () => {
  const catalog = JSON.parse(readFileSync(new URL('./senderismo_web/rutas.json', import.meta.url), 'utf8'))
  const variants = catalog.filter(route => route.id !== route.areaId)
  assert.deepEqual(variants.map(route => route.areaId), ['churup', 'wilcacocha'])
  for (const variant of variants) {
    const original = catalog.find(route => route.id === variant.areaId)
    assert.notDeepEqual(variant.track, original.track)
    assert.deepEqual([variant.track[0], variant.track.at(-1)], [original.track[0], original.track.at(-1)])
  }
})

test('combina solo caminos conectados por nodos de OpenStreetMap', () => {
  const catalog = JSON.parse(readFileSync(new URL('./senderismo_web/rutas.json', import.meta.url), 'utf8'))
  const byId = new Map(catalog.map(route => [route.id, route]))
  const graph = trailNetwork(catalog)
  const direct = byId.get('churup').track, variant = byId.get('churup-mirador').track
  const end = direct.at(-1), stop = variant[Math.floor(variant.length / 2)]
  const result = graph.trace([direct[0], stop, end])
  assert.deepEqual([result[0], result.at(-1)], [direct[0], end])
  assert(result.some(point => point.join(',') === stop.join(',')))
  assert.equal(graph.trace([direct[0], byId.get('paron').track.at(-1)]), null)
  assert.equal(graph.nearest([0, 0]), undefined)
})

test('los tramos GPX quedan separados y se escapan nombres', () => {
  const gpx = exportGpx('Rutas A & B', [
    [[-77.5, -9.4], [-77.49, -9.4]], [[-77.6, -9.3], [-77.61, -9.3]]
  ])
  assert.equal((gpx.match(/<trkseg>/g) || []).length, 2)
  assert.match(gpx, /Rutas A &amp; B/)
})

test('respeta la llegada del transporte y la hora límite en el destino', () => {
  // Llega al inicio a las 08:45 y debe estar en el destino antes de las 12:30: con 6 h, 55 % de subida (3 h 18 min).
  const plans = compareDepartures(data, 360, date, Date.now(), 'ia', { earliest: 8 * 60 + 45, turn: 12 * 60 + 30 })
  assert.deepEqual(plans.map(plan => plan.hour.slice(11, 16)), ['09:00'])
})

test('en época de lluvias penaliza las horas de tarde en el sendero', () => {
  assert.equal(afternoonHours('2026-12-09T09:00-05:00', 360), 2)    // 09:00–15:00: 2 h después de las 13:00
  assert.equal(afternoonHours('2026-12-09T06:00-05:00', 360), 0)
  assert.equal(afternoonHours('2026-07-15T11:00-05:00', 360), 0)    // julio: época seca
  const rainy = { ...data, meta: { ...data.meta, horas: data.meta.horas.map(h => h.replace('2024-07', '2024-12')) } }
  const day = '2024-12-15'
  const [dry, wet] = [compareDepartures(data, 360, date), compareDepartures(rainy, 360, day)]
  assert.equal(wet.at(-1).exposure - dry.at(-1).exposure, 8)        // sale 11:00, vuelve 17:00: 4 h de tarde × 2
  assert.equal(wet[0].exposure, dry[0].exposure)                    // sale 06:00: vuelve a las 12:00
})
