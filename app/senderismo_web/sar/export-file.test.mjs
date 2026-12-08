import assert from 'node:assert/strict'
import {test} from 'node:test'
import {canShareSarFile, exportAppFile, exportSarFile} from './export-file.mjs'

test('envía el mismo JSON al selector de Android y devuelve su estado', async t => {
  const exportFile = t.mock.fn(async ({action}) => ({status: action === 'share' ? 'dismissed' : 'cancelled'}))
  globalThis.Capacitor = {getPlatform: () => 'android', Plugins: {SarFiles: {exportFile}}}
  t.after(() => { delete globalThis.Capacitor })

  const name = 'informe-sar.json', mimeType = 'application/json'
  const report = {mission: {title: 'Simulacro'} }
  assert.equal(canShareSarFile(name, mimeType), true)
  assert.equal(await exportSarFile(name, mimeType, report), 'cancelled')
  assert.equal(await exportSarFile(name, mimeType, report, 'share'), 'dismissed')
  assert.deepEqual(exportFile.mock.calls.map(call => call.arguments[0].action), ['save', 'share'])
  assert.deepEqual(JSON.parse(exportFile.mock.calls[0].arguments[0].contents), report)
  delete globalThis.Capacitor.Plugins.SarFiles
  await assert.rejects(exportSarFile(name, mimeType, report), /complemento de exportación/)
})

test('preserva el XML del recorrido al abrir el selector de Android', async t => {
  const exportFile = t.mock.fn(async () => ({status: 'saved'}))
  globalThis.Capacitor = {getPlatform: () => 'android', Plugins: {SarFiles: {exportFile}}}
  t.after(() => { delete globalThis.Capacitor })

  const filename = 'recorrido-2026-12-02T1400.gpx'
  const contents = '<?xml version="1.0"?><gpx><trk/></gpx>'
  assert.equal(await exportAppFile(filename, 'application/gpx+xml', contents), 'saved')
  assert.deepEqual(exportFile.mock.calls[0].arguments[0], {filename, contents, action:'save'})
})
