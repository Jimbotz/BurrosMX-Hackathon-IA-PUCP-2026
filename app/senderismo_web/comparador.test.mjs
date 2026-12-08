import test from 'node:test'
import assert from 'node:assert/strict'
import { cellAt, color, extent, intersect, pixels, sample, sharedRange, threeHourly } from './comparador.mjs'
import { apiUrl, setApiBase } from './api.mjs'

// Grilla 2 × 3 con la fila 0 al sur, como devuelve /api/meteo/grid para el modelo.
const grid = { latitudes: [-10, -9], longitudes: [-78, -77.5, -77], values: [[0, 1, 2], [3, null, 5]] }

test('escala común con ambas grillas y paleta en sus extremos', () => {
  assert.deepEqual(sharedRange([grid, { ...grid, values: [[-4, 0, 0], [0, 0, 9]] }]), { min: -4, max: 9 })
  assert.deepEqual(sharedRange([{ ...grid, values: [[2, 2, 2], [2, null, 2]] }]), { min: 1.5, max: 2.5 })
  assert.equal(sharedRange([{ ...grid, values: [[null, null, null], [null, null, null]] }]), null)
  assert.deepEqual(color(0), [68, 1, 84])
  assert.deepEqual(color(1), [253, 231, 37])
})

test('imagen con el norte arriba y celdas sin valor transparentes', () => {
  const px = pixels(grid, { min: 0, max: 5 })
  assert.deepEqual([...px.slice(0, 4)], [...color(3 / 5), 255])   // arriba a la izquierda = fila norte, columna oeste
  assert.equal(px[1 * 4 + 3], 0)                                   // el null de la fila norte
  assert.deepEqual([...px.slice(3 * 4, 3 * 4 + 4)], [...color(0), 255])
  const north = pixels({ ...grid, latitudes: [-9, -10], values: [[3, null, 5], [0, 1, 2]] }, { min: 0, max: 5 })
  assert.deepEqual([...north], [...px])                            // mismo resultado si la grilla viene con el norte primero
})

test('celda bajo un punto y extensión por bordes de celda', () => {
  assert.equal(cellAt(grid, -9.9, -77.98), 0)
  assert.equal(cellAt(grid, -9.1, -77.02), 5)
  assert.equal(cellAt(grid, -9.1, -77.5), null)
  assert.equal(cellAt(grid, -11, -77.5), null)
  assert.deepEqual(extent(grid), [[-10.5, -78.25], [-8.5, -76.75]])
})

test('grillas recortadas al recuadro común, en bloques y sin interpolar', () => {
  const coarse = { latitudes: [-10, -9], longitudes: [-78, -77], values: [[1, 2], [3, 4]] }   // celdas de 1°: -10,5…-8,5 y -78,5…-76,5
  assert.deepEqual(intersect([[-10, -78], [-9, -77]], [[-10.5, -78.5], [-9.2, -76.9]]), [[-10, -78], [-9.2, -77]])
  const c = sample(coarse, [[-10, -78], [-9, -77]], .25)                                      // 4 × 4 píxeles
  assert.deepEqual(extent(c), [[-10, -78], [-9, -77]])
  assert.deepEqual(c.values, [[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]])
  assert.deepEqual(sample(coarse, [[-20, -78], [-19.5, -77.5]], .25).values, [[null, null], [null, null]])
})

test('horas cada 3 h desde la hora en curso, en UTC', () => {
  assert.deepEqual(threeHourly(Date.parse('2026-12-08T13:40:00Z'), 3), ['2026-12-08T15:00:00Z', '2026-12-08T18:00:00Z', '2026-12-08T21:00:00Z'])
  assert.deepEqual(threeHourly(Date.parse('2026-12-08T22:10:00Z'), 2), ['2026-12-09T00:00:00Z', '2026-12-09T03:00:00Z'])
  assert.equal(threeHourly(Date.parse('2026-12-08T09:30:00Z'), 1)[0], '2026-12-08T09:00:00Z')
})

test('dirección del servidor: mismo origen por defecto y solo http(s) limpio', () => {
  assert.equal(apiUrl('/api/meteo/puntos'), '/api/meteo/puntos')
  assert.equal(apiUrl('api/x', 'http://local/api/x'), 'http://local/api/x')
  assert.throws(() => setApiBase('ftp://servidor'), /http/)
  assert.throws(() => setApiBase('https://u:p@servidor'), /http/)
})
