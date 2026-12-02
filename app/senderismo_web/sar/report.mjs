import {validateEquipment} from './equipment-store.mjs'
import {horizon, SOURCES} from './operational-windows.mjs'
import {sectorGeoJSON} from './search-geometry.mjs'

export const WEATHER_LABELS = {
  demo: 'Demostración sintética',
  historico: 'Datos históricos',
  vivo: 'Pronóstico actual'
}
export const REPORT_NOTICE = 'Prototipo para misiones ficticias. La compatibilidad meteorológica describe muestras y límites configurados. La decisión de operar requiere una evaluación independiente.'

let latest = null

function evaluationContext(mission, sector, profile) {
  return {
    mission_id: mission.id, mission_updated_at: mission.updated_at,
    sector_id: sector.id, sector_geometry: sector.geometry,
    equipment: {id: profile.id, ...validateEquipment(profile)}
  }
}

// Session memory contains sector statistics and metadata only.
export function captureEvaluation({mission, sector, profile, mode, times, data}, now = new Date()) {
  latest = structuredClone({
    context: evaluationContext(mission, sector, profile),
    mode, times, evaluated_at: now.toISOString(),
    unavailable: data.unavailable, rows: data.rows, intervals: data.intervals
  })
}

export function reportEvaluationSelection(mission, snapshot = latest) {
  if (!mission || snapshot?.context.mission_id !== mission.id) return null
  const {sector_id, equipment: {id}} = snapshot.context
  return {sector_id, equipment_id: id}
}

export function createReport({mission, sector, profile, now = new Date(), snapshot = latest}) {
  if (!mission) throw new Error('Selecciona una misión.')
  const plan = mission.search_plan ?? null
  const selectedSector = plan?.sectors.find(item => item.id === sector?.id) ?? null
  const equipment = profile ? {id: profile.id, ...validateEquipment(profile)} : null
  let weather = {status: 'none'}
  if (snapshot && selectedSector && equipment) {
    const context = evaluationContext(mission, selectedSector, equipment)
    if (JSON.stringify(snapshot.context) !== JSON.stringify(context)) {
      weather = {status: 'different-context'}
    } else if (snapshot.mode === 'vivo' && snapshot.times[0] !== horizon('vivo', now)[0]) {
      weather = {status: 'stale'}
    } else if (snapshot.unavailable || !SOURCES.some(source =>
      snapshot.rows[source].some(row => row.state === 'compatible' || row.state === 'outside'))) {
      weather = {status: 'unavailable', mode: snapshot.mode, evaluated_at: snapshot.evaluated_at}
    } else {
      weather = {status: 'included', ...snapshot}
    }
  }
  const {id, title, type, status, description, latitude, longitude, updated_at} = mission
  return structuredClone({
    schema_version: 1,
    generated_at: now.toISOString(),
    time_zone: 'America/Lima',
    mission: {id, title, type, status, description, updated_at},
    last_known_position: latitude == null || longitude == null ? null : {latitude, longitude},
    search_area: plan ? {geometry: plan.geometry, area_km2: plan.area_km2, grid: plan.grid} : null,
    sectors: sectorGeoJSON(id, plan?.sectors ?? []),
    selected_sector_id: selectedSector?.id ?? null,
    equipment,
    weather,
    attribution: {application: 'BurrosMX / AndesGuard AI', source_labels: {ia: 'Modelo BurrosMX', gfs: 'NOAA GFS'}},
    notice: REPORT_NOTICE
  })
}
