import {createMissionStore, MISSION_STATES, MISSION_TYPES} from './mission-store.mjs'
import {createEquipmentStore, TYPES} from './equipment-store.mjs'
import {rememberMission, resolveMission} from './navigation.mjs'
import {SOURCES} from './operational-windows.mjs'
import {createReport, reportEvaluationSelection, REPORT_NOTICE, WEATHER_LABELS} from './report.mjs'
import {canShareSarFile, exportMessages, exportSarFile} from './export-file.mjs'

const peru = new Intl.DateTimeFormat('es-PE', {timeZone: 'America/Lima', dateStyle: 'short', timeStyle: 'short'})
const date = iso => peru.format(new Date(iso))
const area = value => `${value.toFixed(3)} km²`
const conditions = {
  none: 'Sin evaluación meteorológica.',
  'different-context': 'La última evaluación corresponde a otra selección o los datos del informe cambiaron.',
  stale: 'La evaluación del pronóstico quedó fuera de la hora vigente.',
  unavailable: 'La evaluación no produjo muestras utilizables.'
}

function add(parent, tag, text, className) {
  const el = document.createElement(tag)
  el.textContent = text
  if (className) el.className = className
  parent.append(el)
  return el
}

function options(select, items, label, empty) {
  select.replaceChildren()
  if (empty) select.add(new Option(empty, ''))
  for (const item of items) select.add(new Option(label(item), item.id))
  select.disabled = !items.length
}

function renderPreview(target, report) {
  target.replaceChildren()
  const mission = report.mission
  add(target, 'h2', mission.title)
  add(target, 'p', `${MISSION_TYPES[mission.type]} · ${MISSION_STATES[mission.status]} · Generado ${date(report.generated_at)} (Perú)`)
  if (mission.description) add(target, 'p', mission.description)
  const pos = report.last_known_position
  add(target, 'p', pos ? `Última posición conocida · ${pos.latitude}, ${pos.longitude}` : 'Sin posición conocida.')
  add(target, 'h3', 'Área y sectores')
  add(target, 'p', report.search_area ? `Área de búsqueda · ${area(report.search_area.area_km2)}` : 'Sin área de búsqueda guardada.')
  if (report.sectors.features.length) {
    const list = add(target, 'ul', '')
    for (const {properties: {id, area_km2}} of report.sectors.features) {
      add(list, 'li', `${id} · ${area(area_km2)}${id === report.selected_sector_id ? ' · Seleccionado' : ''}`)
    }
  }
  add(target, 'h3', 'Equipo y límites')
  const p = report.equipment
  add(target, 'p', p ? `${p.name} · ${TYPES[p.type]} · ${p.tmin} a ${p.tmax} °C · HR ≤ ${p.humidity}% · Viento ≤ ${p.wind} m/s` : 'Sin equipo seleccionado.')
  add(target, 'h3', 'Evaluación meteorológica')
  const weather = report.weather
  if (weather.status !== 'included') {
    add(target, 'p', conditions[weather.status])
    return
  }
  add(target, 'p', WEATHER_LABELS[weather.mode], 'ag-ops-mode')
  add(target, 'p', `Consultada ${date(weather.evaluated_at)} · Horizonte ${date(weather.times[0])} a ${date(weather.times.at(-1))} (Perú)`)
  for (const source of SOURCES) {
    const rows = weather.rows[source]
    const coverage = rows.flatMap(row => Object.values(row.fields).map(field => field.stats?.valid_pct)).filter(Number.isFinite)
    add(target, 'h4', source.toUpperCase())
    const count = state => rows.filter(row => row.state === state).length
    add(target, 'p', `${count('compatible')} compatibles · ${count('outside')} fuera de límites · ${count('unknown')} no evaluables`)
    if (coverage.length) add(target, 'p', `Cobertura válida mínima de los campos con datos · ${Math.min(...coverage).toFixed(2)}%`)
    const list = add(target, 'ul', '')
    if (!weather.intervals[source].length) add(list, 'li', 'Sin intervalos compatibles.')
    for (const value of weather.intervals[source]) {
      add(list, 'li', `${date(value.start)}${value.start === value.end ? '' : ` a ${date(value.end)}`} · ${value.samples} muestra(s)`)
    }
  }
}

export function mountSarReport(container, missionId) {
  container.innerHTML = `<section class="ag-sar-page ag-ops">
    <h1 id="page-title" tabindex="-1">Informes SAR</h1>
    <section class="panel ag-ops-panel">
      <div class="ag-ops-fields">
        <label>Misión<select id="ag-report-mission"></select></label>
        <label>Sector<select id="ag-report-sector"></select></label>
        <label>Equipo<select id="ag-report-equipment"></select></label>
      </div>
      <a href="#sar-misiones">Gestionar misiones</a>
      <a href="#sar-ventanas">Evaluar ventanas operativas</a>
      <div class="ag-ops-actions">
        <button class="button primary" type="button" id="ag-report-json">Exportar informe JSON</button>
        <button class="button secondary" type="button" id="ag-report-geojson">Exportar sectores GeoJSON</button>
        <button class="button secondary" type="button" id="ag-report-share-json" hidden>Compartir informe JSON</button>
        <button class="button secondary" type="button" id="ag-report-share-geojson" hidden>Compartir sectores GeoJSON</button>
      </div>
      <p role="status" id="ag-report-status"></p>
    </section>
    <section class="panel ag-ops-panel" id="ag-report-preview" aria-label="Vista previa del informe"></section>
    <aside class="ag-notice"><p>${REPORT_NOTICE}</p><a href="creditos.html">Fuentes y créditos</a></aside>
  </section>`
  const selector = id => container.querySelector(`#ag-report-${id}`)
  const mission = selector('mission'), sector = selector('sector'), gear = selector('equipment')
  const preview = selector('preview'), status = selector('status'), json = selector('json'), geo = selector('geojson')
  const shareJson = selector('share-json'), shareGeo = selector('share-geojson')
  const jsonFile = ['informe-sar.json', 'application/json']
  const geoFile = ['sectores-sar.geojson', 'application/geo+json']
  shareJson.hidden = !canShareSarFile(...jsonFile)
  shareGeo.hidden = !canShareSarFile(...geoFile)
  let missions = [], profiles = [], report = null, exporting = false

  const selected = () => missions.find(item => item.id === mission.value)
  const updateActions = () => {
    json.disabled = shareJson.disabled = exporting || !report
    geo.disabled = shareGeo.disabled = exporting || !report?.sectors.features.length
  }
  const render = (value, message = '') => {
    report = value
    preview.hidden = !report
    status.textContent = message
    updateActions()
    if (report) renderPreview(preview, report)
  }
  const build = () => createReport({
    mission: createMissionStore().list().find(item => item.id === mission.value),
    sector: {id: sector.value},
    profile: createEquipmentStore().list().find(item => item.id === gear.value)
  })
  const update = () => {
    if (!selected()) return render(null, 'Crea una misión ficticia para preparar un informe.')
    try { render(build()) } catch (error) { render(null, error.message) }
  }
  function changeMission() {
    const item = selected()
    if (item) rememberMission(item.id)
    options(sector, item?.search_plan?.sectors ?? [], option => option.id, 'Sin sector')
    const context = reportEvaluationSelection(item)
    sector.value = item?.search_plan?.sectors.some(s => s.id === context?.sector_id) ? context.sector_id : ''
    gear.value = profiles.some(p => p.id === context?.equipment_id) ? context.equipment_id : ''
    update()
  }
  function comparable(value) {
    const {generated_at, ...content} = value
    return JSON.stringify(content)
  }
  async function exportFile(geojson, action) {
    if (!report || exporting) return
    try {
      const fresh = build()
      if (comparable(fresh) !== comparable(report)) {
        render(fresh, 'Los datos cambiaron. Revisa la vista previa antes de exportar.')
        return
      }
      exporting = true
      updateActions()
      status.textContent = ''
      const result = await exportSarFile(...(geojson ? geoFile : jsonFile), geojson ? report.sectors : report, action)
      status.textContent = exportMessages[result] ?? ''
    } catch (error) {
      status.textContent = error.message
    } finally {
      exporting = false
      updateActions()
    }
  }
  try {
    missions = createMissionStore().list()
    profiles = createEquipmentStore().list()
    options(mission, missions, item => item.title)
    options(gear, profiles, option => option.name, 'Sin equipo')
    mission.value = resolveMission(missions, missionId) ?? ''
    changeMission()
  } catch (error) {
    render(null, error.message)
  }
  mission.onchange = changeMission
  sector.onchange = gear.onchange = update
  json.onclick = () => exportFile(false, 'save')
  geo.onclick = () => exportFile(true, 'save')
  shareJson.onclick = () => exportFile(false, 'share')
  shareGeo.onclick = () => exportFile(true, 'share')
}
