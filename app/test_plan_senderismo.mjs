import assert from 'node:assert/strict'
import test from 'node:test'
import { compareDepartures } from './senderismo_web/plan.mjs'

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
