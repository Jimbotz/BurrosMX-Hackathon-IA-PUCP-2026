import {after, before, test} from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {start} from './tracking/e2e/browser.mjs'

let env
before(async () => { env = await start({ offline: true }) })
after(() => env?.close())

test('conserva la misión y exporta el informe SAR y sus sectores en web móvil', async () => {
  const context = await env.browser.newContext({viewport:{width:390, height:844}, acceptDownloads:true})
  try {
    const page = await context.newPage()
    const errors = []
    page.on('pageerror', error => errors.push(error.message))
    await page.goto(env.url('senderismo_web/index.html#sar-mas'))
    await page.getByRole('link', {name:/Informes SAR/}).click()
    // Sin misiones solo se ofrece crear una; los controles del informe quedan ocultos.
    await page.getByText('Primero crea una misión ficticia.').waitFor()
    assert.equal(await page.getByRole('button', {name:'Exportar informe JSON'}).isVisible(), false)

    await page.getByRole('link', {name:'Crear misión'}).click()
    await page.getByRole('button', {name:/Nueva misión/}).click()
    await page.getByRole('textbox', {name:'Título de la misión'}).fill('Simulacro de evaluación final')
    await page.getByRole('button', {name:'Guardar misión'}).click()

    await page.evaluate(async () => {
      const {createMissionStore} = await import(new URL('./sar/mission-store.mjs', location.href).href)
      const {createEquipmentStore} = await import(new URL('./sar/equipment-store.mjs', location.href).href)
      const store = createMissionStore()
      store.saveSearchPlan(store.list()[0].id, {
        latitude:-9.6, longitude:-77.7, grid:2,
        vertices:[[-77.8,-9.7], [-77.5,-9.7], [-77.5,-9.4], [-77.8,-9.4]]
      })
      createEquipmentStore().save({name:'Brigada de prueba', type:'ground', tmin:-10, tmax:40, humidity:100, wind:40})
      location.hash = 'sar-ventanas'
    })
    await page.getByRole('combobox', {name:'Datos', exact:true}).selectOption('demo')
    await page.getByRole('button', {name:'Evaluar 24 horas'}).click()
    await page.getByRole('link', {name:'Ver informe de esta misión'}).click()
    await page.locator('#ag-report-preview').getByText('Demostración sintética', {exact:true}).waitFor()

    async function download(label, filename) {
      const [file] = await Promise.all([
        page.waitForEvent('download'),
        page.getByRole('button', {name:label, exact:true}).click()
      ])
      assert.equal(file.suggestedFilename(), filename)
      return JSON.parse(await readFile(await file.path(), 'utf8'))
    }

    const report = await download('Exportar informe JSON', 'informe-sar.json')
    const sectors = await download('Exportar sectores GeoJSON', 'sectores-sar.geojson')
    assert.equal(report.mission.title, 'Simulacro de evaluación final')
    assert.equal(sectors.type, 'FeatureCollection')
    assert.equal(report.weather.mode, 'demo')
    assert.equal(report.weather.rows.ia.length, 24)
    assert.equal(report.weather.rows.gfs.length, 24)
    assert.equal(sectors.features.length, 4)
    assert.deepEqual(report.sectors, sectors)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))

    const otherSector = sectors.features.find(feature => feature.properties.id !== report.selected_sector_id)
    assert.ok(otherSector)
    await page.getByRole('combobox', {name:'Sector', exact:true}).selectOption(otherSector.properties.id)
    const changed = await download('Exportar informe JSON', 'informe-sar.json')
    assert.equal(changed.weather.status, 'different-context')

    await page.reload()
    await page.locator('#ag-report-preview').getByText('Sin evaluación meteorológica.').waitFor()
    await page.getByRole('heading', {name:report.mission.title}).waitFor()
    assert.deepEqual(errors, [])
  } finally {
    await context.close()
  }
})
