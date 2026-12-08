import test from 'node:test'
import assert from 'node:assert/strict'
import { coverMap } from './mapa-base.mjs'

// Mapa falso: solo lo que usa coverMap. fill/fit son los zooms de "llenar" y "que quepa todo".
// zone: tamaño de la zona en píxeles a zoom 0 (ancho, alto); el mapa mide 400 × 500.
const fakeMap = (fill, fit, zone) => {
  const calls = {}
  const point = (x, y) => ({ x, y, subtract: o => point(x - o.x, y - o.y) })
  return { calls, options: {}, getSize: () => ({ x: 400, y: 500 }), on: (k, f) => { calls[k] = f },
    project: corner => corner === 'ne' ? point(...zone) : point(0, 0),
    getBoundsZoom: (_, inside) => inside ? fill : fit,
    setMaxBounds(b) { calls.max = b }, setMinZoom(z) { calls.min = z } }
}
const bounds = { pad: k => ({ padded: k }), getNorthEast: () => 'ne', getSouthWest: () => 'sw' }

test('llena el mapa si se sigue viendo casi toda la zona, y si no la muestra entera', () => {
  globalThis.L = { latLngBounds: () => bounds }
  // Zona casi con la forma del mapa: llena aunque, con saltos enteros de zoom, llenar y encajar difieran en 1.
  const phone = coverMap(fakeMap(9.4, 8, [4, 6]), bounds)
  assert.equal(phone.calls.min, 9.4)
  assert.equal(phone.calls.max, bounds)
  assert.equal(phone.options.maxBoundsViscosity, 1)
  const wide = coverMap(fakeMap(10.5, 9, [4, 15]), bounds)  // zona mucho más alta que el mapa
  assert.equal(wide.calls.min, 8.5)
  assert.deepEqual(wide.calls.max, { padded: .12 })
  assert.equal(typeof wide.calls.resize, 'function')
})
