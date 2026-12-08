import test from 'node:test'
import assert from 'node:assert/strict'
import { coverMap } from './mapa-base.mjs'

// Mapa falso: solo lo que usa coverMap. fill/fit son los zooms de "llenar" y "que quepa todo".
const fakeMap = (fill, fit) => {
  const calls = {}
  return { calls, options: {}, getSize: () => ({ x: 400, y: 500 }), on: (k, f) => { calls[k] = f },
    getBoundsZoom: (_, inside) => inside ? fill : fit,
    setMaxBounds(b) { calls.max = b }, setMinZoom(z) { calls.min = z } }
}
const bounds = { pad: k => ({ padded: k }) }

test('llena el mapa si se sigue viendo casi toda la zona, y si no la muestra entera', () => {
  globalThis.L = { latLngBounds: () => bounds }
  const phone = coverMap(fakeMap(9.4, 9), bounds)
  assert.equal(phone.calls.min, 9.4)
  assert.equal(phone.calls.max, bounds)
  assert.equal(phone.options.maxBoundsViscosity, 1)
  const wide = coverMap(fakeMap(10.5, 9), bounds)
  assert.equal(wide.calls.min, 8.5)
  assert.deepEqual(wide.calls.max, { padded: .12 })
  assert.equal(typeof wide.calls.resize, 'function')
})
