import test from 'node:test'
import assert from 'node:assert/strict'
import { chart, daysOf, extremes, gradient, hoursFrom, indexAt, peru, shade, timeIndex, track } from './clima.mjs'

test('escala fija: 0 °C es el gris neutro, los extremos se recortan y viento/humedad son secuenciales', () => {
  assert.deepEqual(shade('temperature_c', 0), [239, 239, 239])
  assert.deepEqual(shade('temperature_c', -40), shade('temperature_c', -12))
  assert.deepEqual(shade('temperature_c', 99), [143, 29, 33])
  assert.ok(shade('temperature_c', -6)[2] > shade('temperature_c', -6)[0], 'bajo cero tira a azul')
  assert.deepEqual(shade('humidity_pct', 0), [204, 227, 253])
  assert.ok(shade('wind_speed_mps', 15)[1] > shade('wind_speed_mps', 15)[2], 'el viento va en verdes, no en los azules de la humedad')
  assert.match(gradient('temperature_c'), /#efefef 33\.3%/)
})

test('horas en punto desde la hora en curso, en el formato de la API', () => {
  assert.deepEqual(hoursFrom(Date.parse('2026-12-08T14:37:12Z'), 3), ['2026-12-08T14:00:00Z', '2026-12-08T15:00:00Z', '2026-12-08T16:00:00Z'])
})

test('series en unidades de pantalla, extremos sin nulos', () => {
  const series = [
    { time: '2026-12-08T05:00:00Z', ia: { temperature_c: -2, wind_speed_mps: 5 }, gfs: { temperature_c: 4, wind_speed_mps: 2 } },
    { time: '2026-12-08T06:00:00Z', ia: null, gfs: { temperature_c: 5, wind_speed_mps: 3 } },
    { time: '2026-12-08T07:00:00Z', ia: { temperature_c: 3, wind_speed_mps: 1 }, gfs: { temperature_c: 6, wind_speed_mps: 4 } },
  ]
  assert.deepEqual(track(series, 'wind_speed_mps', 'ia'), [18, null, 3.6])
  assert.deepEqual(extremes(track(series, 'temperature_c', 'ia')), { min: 0, max: 2 })
  assert.equal(extremes([null, null]), null)
  const svg = chart(series, 'temperature_c', 2)
  assert.match(svg, /^<svg viewBox="0 0 340 170" role="img"/)
  assert.match(svg, /class="wx-zero"/, 'temperatura con valores bajo y sobre 0 °C marca la línea de congelación')
  assert.match(svg, /stroke-dasharray="5 4"/, 'GFS punteado')
  assert.match(svg, /<text[^>]*class="wx-xlabel">mar\.?</, 'medianoche de Perú (05 UTC) lleva el día')
  assert.equal((svg.match(/<circle/g) ?? []).length, 2)
  assert.equal(chart([{ time: series[0].time, ia: null, gfs: null }], 'temperature_c', 0), '')
})

test('posición en la gráfica → índice de la serie', () => {
  assert.equal(indexAt(0, 48), 0)
  assert.equal(indexAt(340, 48), 47)
  assert.equal(indexAt(34 + (340 - 44) / 2, 3), 1)
})

test('día y hora de Perú: botones por día y deslizador de 0 a 23 h', () => {
  assert.deepEqual(peru('2026-12-09T04:00:00Z'), { date: '2026-12-08', hour: 23 })
  const times = hoursFrom(Date.parse('2026-12-08T15:00:00Z'), 40)      // mar 10:00 → jue 01:00 en Perú
  assert.deepEqual(daysOf(times), ['2026-12-08', '2026-12-09', '2026-12-10'])
  assert.equal(times[timeIndex(times, '2026-12-09', 0)], '2026-12-09T05:00:00Z')
  assert.equal(times[timeIndex(times, '2026-12-08', 6)], '2026-12-08T15:00:00Z', 'hora ya pasada → la primera del día')
  assert.equal(times[timeIndex(times, '2026-12-10', 18)], '2026-12-10T06:00:00Z', 'más allá del pronóstico → la última')
  assert.equal(timeIndex(times, '2026-12-11', 12), -1)
})
