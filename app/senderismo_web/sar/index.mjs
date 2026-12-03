import { mountMissionManager } from './mission-ui.mjs'
import { createMissionStore, MISSION_STATES } from './mission-store.mjs'
import { resolveMission } from './navigation.mjs'
import { REGION } from './search-geometry.mjs'
import { mountSosPanel } from '../tracking/sos-panel.mjs'

const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`
const notice = `<aside class="ag-notice"><strong>Alcance del prototipo</strong><p>Esta interfaz no está conectada con servicios oficiales de emergencia. Usa únicamente datos ficticios. Las estimaciones meteorológicas son herramientas de apoyo y no garantías de seguridad operativa.</p></aside>`
const link = (href, glyph, title, description) => `<a class="panel ag-sar-link" href="#${href}"><span class="ag-sar-link-icon">${icon(glyph)}</span><span><strong>${title}</strong><small>${description}</small></span>${icon('arrow')}</a>`

export function renderSarHome(container) {
  container.innerHTML = `<section class="ag-sar-hero"><div><p class="ag-eyebrow">ANDESGUARD AI / ANDESSAR</p><h1 id="page-title" tabindex="-1">Centro de operaciones</h1><p>Planificación y apoyo meteorológico para operaciones de búsqueda y rescate.</p><span class="ag-model-tag">Prototipo en desarrollo</span></div></section>
  <section class="ag-dashboard-stats" aria-label="Indicadores locales">
    <article class="ag-stat"><span>Misiones activas</span><strong id="ag-active-missions">—</strong><small>Actualmente en curso</small></article>
    <article class="ag-stat"><span>Sectores guardados</span><strong id="ag-sector-count">—</strong><small>En todas las misiones locales</small></article>
    <article class="ag-stat"><span>Incidentes SOS</span><strong>—</strong><small>Ver en «SOS recibidos»</small></article>
    <article class="ag-stat"><span>Motor meteorológico</span><strong>IA / GFS</strong><small>Capas y ventanas por sector</small></article>
  </section>
  <section class="panel ag-selected-mission"><p class="eyebrow">MISIÓN SELECCIONADA</p><h2 id="ag-current-title">Sin misión</h2><p class="ag-muted" id="ag-current-detail">Crea una misión ficticia para comenzar.</p><a id="ag-current-link" href="#sar-misiones" class="button primary">Gestionar misiones</a></section>
  <section class="ag-sar-actions ag-sar-compact"><p class="eyebrow">HERRAMIENTAS OPERATIVAS</p><h2>Accesos rápidos</h2><div class="ag-sar-links">
    ${link('sar-sos','pin','SOS recibidos','Alertas de senderistas en tiempo real, con el pronóstico en el lugar.')}
    ${link('sar-misiones','bookmark','Misiones','Crear, editar y consultar incidentes ficticios.')}
    ${link('sar-mapa','map','Mapa operativo','Delimitar áreas y generar sectores.')}
    ${link('sar-meteo','cloud','Análisis meteorológico','Capas y estadísticas por sector.')}
    ${link('sar-mas','more','Más herramientas','Ventanas, equipos e informes.')}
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
}

// SOS enviados desde Senda (Supabase, tiempo real). Devuelve la función que desmonta el panel y su mapa.
export function renderSarSos(container) {
  container.innerHTML = `<section class="ag-sar-page"><p class="eyebrow">ANDESSAR · SOS DE SENDERISTAS</p><h1 id="page-title" tabindex="-1">SOS recibidos</h1><p class="ag-muted">Alertas enviadas desde Senda en tiempo real, con el pronóstico del modelo en el lugar. Inicia sesión con una cuenta rescatista.</p><div id="ag-sos"></div></section>${notice}`
  const [west, south, east, north] = REGION
  const bounds = L.latLngBounds([south, west], [north, east])
  return mountSosPanel(container.querySelector('#ag-sos'), {
    bounds,
    baseLayer: L => L.tileLayer('teselas/satelite/{z}/{x}/{y}.webp', { bounds, minZoom: 7, maxNativeZoom: 13, maxZoom: 16, noWrap: true,
      attribution: 'Copernicus Sentinel-2 · <a href="creditos.html">Fuentes y créditos</a>' }),
  })
}

export function renderSarMissions(container) {
  container.innerHTML = `<section class="ag-sar-page"><p class="eyebrow">ANDESSAR · GESTIÓN LOCAL</p><h1 id="page-title" tabindex="-1">Misiones SAR</h1><button id="ag-create-mission" type="button" class="button primary">+ Nueva misión</button><section id="ag-missions" class="ag-missions" aria-label="Gestión de misiones"></section></section>${notice}`
  mountMissionManager(container)
}

export function renderSarMore(container) {
  container.innerHTML = `<section class="ag-sar-page"><p class="eyebrow">ANDESSAR · HERRAMIENTAS</p><h1 id="page-title" tabindex="-1">Más herramientas</h1><p class="ag-muted">Módulos de apoyo y configuración del perfil.</p><div class="ag-sar-links">
    ${link('sar-ventanas','clock','Ventanas operativas','Comparación de intervalos meteorológicos.')}
    ${link('sar-equipos','target','Perfiles de equipos','Restricciones de drones y brigadas terrestres.')}
    ${link('sar-informes','download','Informes SAR','Vista previa y exportación de misiones.')}
    <a class="panel ag-sar-link" href="creditos.html"><span class="ag-sar-link-icon">${icon('info')}</span><span><strong>Fuentes y créditos</strong><small>Datos, cartografía y atribuciones.</small></span>${icon('arrow')}</a>
    ${link('perfiles','back','Cambiar perfil','Volver al selector de AndesGuard AI.')}
  </div></section>${notice}`
}
