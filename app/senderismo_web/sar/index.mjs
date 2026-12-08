import { mountMissionManager } from './mission-ui.mjs'
import { createMissionStore, MISSION_STATES } from './mission-store.mjs'
import { resolveMission } from './navigation.mjs'
import { REGION } from './search-geometry.mjs'
import { mountSosPanel } from '../tracking/sos-panel.mjs'
import { overdue } from '../tracking/vuelta.mjs'
import { loadServices } from '../services/cargar.mjs'

const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`
const notice = `<aside class="ag-notice"><p><strong>Prototipo.</strong> No está conectado con los servicios de emergencia. El pronóstico es un apoyo, no una garantía de seguridad.</p></aside>`
const link = (href, glyph, title, description) => `<a class="panel ag-sar-link" href="#${href}"><span class="ag-sar-link-icon">${icon(glyph)}</span><span><strong>${title}</strong><small>${description}</small></span>${icon('arrow')}</a>`

export function renderSarHome(container, counts = rescueCounts()) {
  container.innerHTML = `<section class="ag-sar-hero"><div><p class="ag-eyebrow">AndesSAR</p><h1 id="page-title" tabindex="-1">Centro de operaciones</h1></div></section>
  <section class="ag-dashboard-stats" aria-label="Indicadores">
    <a class="ag-stat" href="#sar-sos/abiertos"><span>SOS abiertos</span><strong id="ag-open-sos">—</strong></a>
    <a class="ag-stat" href="#sar-sos/vencidas"><span>Excursiones vencidas</span><strong id="ag-late-trips">—</strong></a>
    <article class="ag-stat"><span>Misiones activas</span><strong id="ag-active-missions">—</strong></article>
    <article class="ag-stat"><span>Sectores guardados</span><strong id="ag-sector-count">—</strong></article>
  </section>
  <section class="panel ag-selected-mission"><p class="eyebrow">MISIÓN SELECCIONADA</p><h2 id="ag-current-title">Sin misión</h2><p class="ag-muted" id="ag-current-detail">Crea una misión ficticia para comenzar.</p><a id="ag-current-link" href="#sar-misiones" class="button primary">Gestionar misiones</a></section>
  <section class="ag-sar-actions ag-sar-compact" aria-label="Herramientas"><div class="ag-sar-links">
    ${link('sar-sos','pin','SOS recibidos','Alertas en tiempo real')}
    ${link('sar-misiones','bookmark','Misiones','Crear y editar')}
    ${link('sar-mapa','map','Mapa operativo','Áreas y sectores')}
    ${link('sar-meteo','cloud','Análisis meteorológico','Capas del modelo y GFS')}
    ${link('sar-mas','more','Más herramientas','Meteo, ventanas, equipos e informes')}
  </div></section>${notice}`
  try {
    const missions = createMissionStore().list()
    container.querySelector('#ag-active-missions').textContent = String(missions.filter(m => m.status === 'active').length)
    container.querySelector('#ag-sector-count').textContent = String(missions.reduce((n,m) => n + (m.search_plan?.sectors?.length ?? 0),0))
    const mission = missions.find(m => m.id === resolveMission(missions))
    if (mission) {
      container.querySelector('#ag-current-title').textContent = mission.title
      container.querySelector('#ag-current-detail').textContent = `${MISSION_STATES[mission.status] ?? 'Estado desconocido'} · ${mission.search_plan?.sectors?.length ?? 0} sectores guardados`
      const a = container.querySelector('#ag-current-link')
      a.href = `#sar-mapa/${encodeURIComponent(mission.id)}`
      a.textContent = 'Abrir mapa de la misión'
    }
  } catch {
    container.querySelector('#ag-current-detail').textContent = 'No se pudo acceder al almacenamiento local.'
  }
  counts.then(c => {
    if (!c || !container.isConnected) return
    container.querySelector('#ag-open-sos').textContent = String(c.sos)
    container.querySelector('#ag-late-trips').textContent = String(c.late)
  })
}

// SOS abiertos y excursiones vencidas sin SOS que RLS deja ver a esta cuenta. null sin servidor o sin sesión.
export async function rescueCounts() {
  try {
    const services = await loadServices()
    if (!await services.auth.currentUser()) return null
    const [open, trips] = await Promise.all([services.incidents.listIncidents({ openOnly: true }), services.expeditions.listRescueExpeditions()])
    const withSos = new Set(open.map(i => i.expedition_id))
    return { sos: open.length, late: trips.filter(e => overdue(e) && !withSos.has(e.id)).length }
  } catch {
    return null
  }
}

// SOS enviados desde Senda (Supabase, tiempo real). Devuelve la función que desmonta el panel y su mapa.
// focus ('abiertos' o 'vencidas', desde los indicadores del inicio): baja a esas fichas en vez de quedarse en el mapa.
export function renderSarSos(container, focus) {
  container.innerHTML = `<section class="ag-sar-page"><h1 id="page-title" tabindex="-1">SOS recibidos</h1><div id="ag-sos"></div></section>`
  const [west, south, east, north] = REGION
  const bounds = L.latLngBounds([south, west], [north, east])
  return mountSosPanel(container.querySelector('#ag-sos'), {
    bounds, compactAccount: true, focus,
    baseLayer: L => L.tileLayer('teselas/satelite/{z}/{x}/{y}.webp', { bounds, minZoom: 7, maxNativeZoom: 13, maxZoom: 16, noWrap: true,
      attribution: 'Copernicus Sentinel-2 · <a href="creditos.html">Fuentes y créditos</a>' }),
  })
}

export function renderSarMissions(container) {
  container.innerHTML = `<section class="ag-sar-page"><h1 id="page-title" tabindex="-1">Misiones SAR</h1><button id="ag-create-mission" type="button" class="button primary">+ Nueva misión</button><section id="ag-missions" class="ag-missions" aria-label="Gestión de misiones"></section></section>`
  mountMissionManager(container)
}

export function renderSarMore(container) {
  container.innerHTML = `<section class="ag-sar-page"><h1 id="page-title" tabindex="-1">Más herramientas</h1><div class="ag-sar-links">
    ${link('sar-meteo','cloud','Análisis meteorológico','Capas del modelo y GFS')}
    ${link('sar-ventanas','clock','Ventanas operativas','Mejor intervalo para operar')}
    ${link('sar-equipos','target','Perfiles de equipos','Drones y brigadas')}
    ${link('sar-informes','download','Informes SAR','Exportar misiones')}
    <a class="panel ag-sar-link" href="creditos.html"><span class="ag-sar-link-icon">${icon('info')}</span><span><strong>Fuentes y créditos</strong><small>Datos y atribuciones</small></span>${icon('arrow')}</a>
    ${link('cuenta','user','Tu cuenta','Sesión y rol de rescatista')}
    ${link('perfiles','back','Cambiar perfil','Senderista o rescate')}
  </div></section>`
}
