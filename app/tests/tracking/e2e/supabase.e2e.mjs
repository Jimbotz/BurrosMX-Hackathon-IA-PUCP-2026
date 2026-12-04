// Prueba entre dispositivos contra un proyecto de Supabase real (services/config.mjs).
// Necesita tres cuentas existentes con la misma contraseña; la de E2E_RESCUER con rol 'rescuer':
//   E2E_HIKER_A, E2E_HIKER_B, E2E_RESCUER (correos) y E2E_PASSWORD.
// Sin esas variables la prueba se omite. Escribe datos de prueba en el proyecto.
import { test, before, after } from 'node:test'
import assert from 'node:assert/strict'
import { start, device, row, waitRow, wait, signIn } from './browser.mjs'
import meteo from '../fixtures/meteo-puntos.json' with { type: 'json' }

const { E2E_HIKER_A, E2E_HIKER_B, E2E_RESCUER, E2E_PASSWORD } = process.env
const skip = !(E2E_HIKER_A && E2E_HIKER_B && E2E_RESCUER && E2E_PASSWORD) && 'faltan E2E_HIKER_A, E2E_HIKER_B, E2E_RESCUER o E2E_PASSWORD'

let env

// El SOS se envía desde la hoja inferior: abrir, elegir el motivo y confirmar.
async function sendSos(page, reason) {
  await page.click('#abrir-sos')
  await page.check(`#hoja-sos [name=motivo][value="${reason}"]`)
  await page.click('#sos')
}
const errors = []
before(async () => { if (!skip) env = await start() })
after(() => env?.close())

test('grupo en tiempo real y SOS: enviado, recibido, atendido y cerrado', { skip }, async () => {
  const R = await device(env, 'senderismo_web/tracking/sar-prueba.html', { onError: e => errors.push(e) })
  // serve.mjs no tiene la API meteorológica (está en app/senderismo.py): se responde con un pronóstico real documentado.
  const meteoRequests = []
  await R.page.route('**/api/meteo/puntos', route => {
    meteoRequests.push(route.request().postDataJSON())
    return route.fulfill({ json: meteo })
  })
  assert.match(await signIn(R.page, E2E_RESCUER, E2E_PASSWORD, '#sos-cuenta'), /\(rescatista\)/)
  await wait(1_500)
  const before = await R.page.$$eval('#sos-incidentes li', items => items.length)

  const A = await device(env, 'senderismo_web/tracking/prueba.html', { onError: e => errors.push(e) })
  assert.match(await signIn(A.page, E2E_HIKER_A, E2E_PASSWORD), /\(senderista\)/)
  await A.page.selectOption('#ruta', 'laguna69')
  await A.page.click('#iniciar')
  await A.page.waitForFunction(() => document.getElementById('exp-id').textContent.length === 36)
  const expeditionId = await A.page.textContent('#exp-id')

  const B = await device(env, 'senderismo_web/tracking/prueba.html', { latitude: -9.0455, longitude: -77.6093, onError: e => errors.push(e) })
  await signIn(B.page, E2E_HIKER_B, E2E_PASSWORD)
  await B.page.click('#abrir-unirse')
  await B.page.fill('#unirse-id', expeditionId)
  await B.page.click('#unirse')
  await B.page.waitForFunction(id => document.getElementById('exp-id').textContent === id, expeditionId, { timeout: 10_000 })

  // Nuevas lecturas cada ~6 s mientras la sincronización (cada 15 s) y el tiempo real hacen su trabajo.
  let moving = true
  const walk = (async () => {
    for (let i = 1; moving && i <= 12; i++) {
      await wait(6_000)
      await A.moveTo(-9.046841 + i * 1e-4, -77.60952)
      await B.moveTo(-9.0455 + i * 1e-4, -77.6093)
    }
  })()
  await Promise.all([waitRow(A.page, 'Grupo', /^1 /, 60_000), waitRow(B.page, 'Grupo', /^1 /, 60_000)])
  assert.match(await row(A.page, 'Último envío'), /^enviadas \d+/)

  await sendSos(A.page, 'Lesión')
  await A.page.waitForFunction(() => /Enviado/.test(document.getElementById('sos-estado').textContent), null, { timeout: 15_000 })

  // El rescatista lo recibe sin recargar.
  await R.page.waitForFunction(n => document.querySelectorAll('#sos-incidentes li').length > n, before, { timeout: 15_000 })
  const first = R.page.locator('#sos-incidentes li').first()
  assert.match(await first.innerText(), /Nuevo: sin atender · Lesión/)

  // Pronóstico del modelo en el lugar del SOS, pedido con la ubicación del incidente.
  const forecast = first.locator('.meteo')
  await forecast.getByText('Pronóstico en el lugar (próximas 2 h · modelo de 3 km, celda a 3187 m)').waitFor({ timeout: 10_000 })
  assert.match(await forecast.innerText(), /Ahora: 17 °C · viento 22 km\/h · humedad 41 %/)
  assert.match(await forecast.innerText(), /Mínima: 16 °C a las .+ · viento máximo: 23 km\/h a las /)
  const sentPoint = meteoRequests.at(-1).points[0]
  assert.ok(Math.abs(sentPoint.latitude + 9.0468) < 0.01 && Math.abs(sentPoint.longitude + 77.6095) < 0.01, JSON.stringify(sentPoint))

  await first.getByRole('button', { name: 'Seguir al grupo' }).click()
  await R.page.waitForFunction(() => document.querySelectorAll('path.leaflet-interactive[stroke="#7a1fa2"]').length >= 2, null, { timeout: 10_000 })

  await first.getByRole('button', { name: 'Atender' }).click()
  await A.page.waitForFunction(() => /Atendido/.test(document.getElementById('sos-estado').textContent), null, { timeout: 15_000 })
  await first.getByRole('button', { name: 'Cerrar' }).click()
  await A.page.waitForFunction(() => /Cerrado/.test(document.getElementById('sos-estado').textContent), null, { timeout: 15_000 })

  moving = false
  await walk
  for (const d of [A, B]) await d.page.click('#finalizar')
})

test('AndesSAR (#sar-sos): recibe el SOS con el pronóstico, lo atiende y lo cierra', { skip }, async () => {
  const R = await device(env, 'senderismo_web/#sar-sos', { onError: e => errors.push(e) })
  await R.page.route('**/api/meteo/puntos', route => route.fulfill({ json: meteo }))
  assert.match(await signIn(R.page, E2E_RESCUER, E2E_PASSWORD, '#sos-cuenta'), /\(rescatista\)/)
  await wait(1_500)
  const before = await R.page.$$eval('#sos-incidentes li', items => items.length)

  const A = await device(env, 'senderismo_web/tracking/prueba.html', { onError: e => errors.push(e) })
  await signIn(A.page, E2E_HIKER_A, E2E_PASSWORD)
  await A.page.selectOption('#ruta', 'laguna69')
  await A.page.click('#iniciar')
  await A.page.waitForFunction(() => document.getElementById('exp-id').textContent.length === 36)
  await sendSos(A.page, 'Me perdí')
  await A.page.waitForFunction(() => /Enviado/.test(document.getElementById('sos-estado').textContent), null, { timeout: 15_000 })

  await R.page.waitForFunction(n => document.querySelectorAll('#sos-incidentes li').length > n, before, { timeout: 15_000 })
  const first = R.page.locator('#sos-incidentes li').first()
  assert.match(await first.innerText(), /Nuevo: sin atender · Me perdí/)
  await first.locator('.meteo').getByText(/^Pronóstico en el lugar \(.*modelo de 3 km/).waitFor({ timeout: 10_000 })

  // Salir y volver desmonta el panel (tiempo real y mapa) y lo monta de nuevo sin errores.
  await R.page.evaluate(() => { location.hash = '#sar' })
  await R.page.getByRole('link', { name: /SOS recibidos/ }).click()
  await R.page.locator('#sos-incidentes li').first().getByRole('button', { name: 'Atender' }).click()
  await A.page.waitForFunction(() => /Atendido/.test(document.getElementById('sos-estado').textContent), null, { timeout: 15_000 })
  await R.page.locator('#sos-incidentes li').first().getByRole('button', { name: 'Cerrar' }).click()
  await A.page.waitForFunction(() => /Cerrado/.test(document.getElementById('sos-estado').textContent), null, { timeout: 15_000 })
  await A.page.click('#finalizar')
})

test('grabar una ruta, guardarla y seguirla como ruta planeada', { skip }, async () => {
  const name = `Ruta e2e ${Date.now().toString(36)}`
  const { page } = await device(env, 'senderismo_web/tracking/prueba.html?simular', { onError: e => errors.push(e) })
  page.removeAllListeners('dialog')
  page.on('dialog', dialog => dialog.accept(dialog.type() === 'prompt' ? name : undefined))
  await signIn(page, E2E_HIKER_A, E2E_PASSWORD)
  await page.selectOption('#ruta', 'churup')
  await page.click('#iniciar')
  await waitRow(page, 'Recorrido', /^0\.[1-9]/, 30_000)
  await page.click('#finalizar')
  await page.click('#guardar-ruta')
  await page.waitForFunction(n => document.getElementById('toast').textContent.includes(n), name, { timeout: 10_000 })

  await page.reload()
  const option = await page.waitForFunction(n =>
    [...document.querySelectorAll('#ruta optgroup option')].find(o => o.textContent === n)?.value, name, { timeout: 15_000 })
  await page.selectOption('#ruta', await option.jsonValue())
  await page.click('#iniciar')
  await waitRow(page, 'Estado en la ruta', /en el sendero/, 15_000)
  await page.click('#finalizar')
})

test('sin errores de JavaScript en las páginas', { skip }, () => {
  assert.deepEqual(errors.map(e => e.message), [])
})
