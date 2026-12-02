// Pruebas en un navegador real, sin servidor de Supabase: almacenamiento local y página de seguimiento.
// Desde la carpeta donde instalaste playwright-core:  node --test "<repo>/app/tests/tracking/e2e/*.e2e.mjs"
import { test, before, after } from 'node:test'
import assert from 'node:assert/strict'
import { start, device, row, waitRow, wait } from './browser.mjs'

let env
const errors = []
before(async () => { env = await start() })
after(() => env.close())

test('IndexedDB: offline.test.html', async () => {
  const { page } = await device(env, 'tests/tracking/offline.test.html', { onError: e => errors.push(e) })
  await page.waitForFunction(() => /^(PASS$|FAIL)/.test(document.getElementById('out').textContent), null, { timeout: 15_000 })
  assert.equal(await page.textContent('#out'), 'PASS')
})

test('seguimiento con GPS del navegador: desvío, pausa, recuperación y exportación', async () => {
  const { page, moveTo } = await device(env, 'senderismo_web/tracking/prueba.html', { onError: e => errors.push(e) })
  await page.selectOption('#ruta', 'laguna69')
  await page.click('#iniciar')
  await waitRow(page, 'GPS', /registrando · señal buena/)
  assert.equal(await row(page, 'Estado en la ruta'), 'en el sendero')
  assert.match(await row(page, 'Progreso en la ruta'), /^0\.\d\d de 6\.\d\d km/)

  // Tres lecturas a ~130 m al este del inicio, separadas más que el intervalo mínimo.
  for (let i = 1; i <= 3; i++) {
    await wait(5_200)
    await moveTo(-9.046841, -77.60952 + 0.0012 + i * 1e-6)
  }
  await waitRow(page, 'Estado en la ruta', /alerta: fuera del sendero/, 5_000)
  // El punto más cercano depende del trazado real (aquí queda al norte); basta con distancia y rumbo.
  assert.match(await row(page, 'Para volver a la ruta'), /^1\d\d m hacia el (norte|noreste|este|sureste|sur|suroeste|oeste|noroeste)$/)
  assert.notEqual(await row(page, 'Fuera del sendero desde'), '—')

  await page.click('#pausar')
  await waitRow(page, 'GPS', /en pausa/, 2_000)
  await page.reload()
  await page.waitForFunction(() => /Excursión recuperada con 4 posiciones/.test(document.getElementById('aviso').textContent))
  assert.equal(await row(page, 'Excursión'), 'en pausa')
  await page.click('#reanudar')
  await waitRow(page, 'GPS', /registrando/, 5_000)

  await page.click('#finalizar')
  await waitRow(page, 'Excursión', /finalizada/, 2_000)
  const [download] = await Promise.all([page.waitForEvent('download'), page.click('#gpx')])
  assert.match(download.suggestedFilename(), /^recorrido-.*\.gpx$/)
  await page.reload()
  await waitRow(page, 'Excursión', /sin iniciar/, 5_000)
})

test('sin errores de JavaScript en las páginas', () => {
  assert.deepEqual(errors.map(e => e.message), [])
})
