// Utilidades de las pruebas de extremo a extremo (navegador real con Playwright).
// Playwright no es dependencia del proyecto: instala playwright-core en una carpeta aparte y ejecuta desde ahí
// (ver docs/GPS_BACKEND.md). Por defecto usa Microsoft Edge; PW_CHANNEL=chrome para Chrome, HEADED=1 para ver la ventana.
import { createRequire } from 'node:module'
import { serve } from '../../serve.mjs'

const { chromium } = createRequire(`${process.cwd()}/`)('playwright-core')

// Sin las cuentas de supabase.e2e.mjs las pruebas corren sin servidor: se oculta services/config.mjs.
// offline: ocultarlo siempre, para pruebas que no usan cuentas (con config.mjs la app exige iniciar sesión).
export async function start({ offline = !process.env.E2E_PASSWORD } = {}) {
  const server = await serve(0, undefined, { hide: offline ? ['/senderismo_web/services/config.mjs'] : [] })
  const browser = await chromium.launch({ channel: process.env.PW_CHANNEL ?? 'msedge', headless: !process.env.HEADED })
  return {
    browser,
    url: path => `${server.url}/${path}`,
    async close() {
      await browser.close()
      server.close()
    },
  }
}

export const wait = ms => new Promise(resolve => setTimeout(resolve, ms))

// Un "dispositivo": contexto aislado (su propio almacenamiento y sesión) con ubicación simulada.
export async function device(env, path, { latitude = -9.046841, longitude = -77.60952, onError } = {}) {
  const context = await env.browser.newContext({ permissions: ['geolocation'], geolocation: { latitude, longitude, accuracy: 10 } })
  // Batería llena: con la batería real de la máquina en ≤ 20 % el ahorro de energía espacia las lecturas y cambia los tiempos.
  await context.addInitScript(() => Object.defineProperty(navigator, 'getBattery', { value: async () => ({ level: 1, charging: true }) }))
  const page = await context.newPage()
  page.on('pageerror', error => onError?.(error))
  page.on('dialog', dialog => dialog.accept(dialog.type() === 'prompt' ? dialog.defaultValue() : undefined))
  await page.goto(env.url(path))
  return { context, page, moveTo: (lat, lon) => context.setGeolocation({ latitude: lat, longitude: lon, accuracy: 10 }) }
}

// Valor de una fila de la tabla de datos de prueba.html.
export const row = (page, term) =>
  page.$$eval('#datos dt', (dts, t) => dts.find(d => d.textContent === t)?.nextElementSibling.textContent, term)

export const waitRow = (page, term, pattern, timeout = 40_000) => page.waitForFunction(([t, source]) =>
  new RegExp(source).test([...document.querySelectorAll('#datos dt')].find(d => d.textContent === t)?.nextElementSibling.textContent ?? ''),
[term, pattern.source], { timeout, polling: 250 })

// root: contenedor del formulario de cuenta (#cuenta en prueba.html, #sos-cuenta en el panel de SOS).
export async function signIn(page, email, password, root = '#cuenta') {
  await page.fill(`${root} [name=email]`, email)
  await page.fill(`${root} [name=password]`, password)
  await page.click(`${root} form button:not([name])`)
  await page.waitForFunction(() => document.querySelector('.sesion span')?.textContent || document.querySelector('.error-cuenta')?.textContent)
  const error = await page.textContent('.error-cuenta')
  if (error) throw new Error(`No se pudo iniciar sesión con ${email}: ${error}`)
  return page.textContent('.sesion span')
}
