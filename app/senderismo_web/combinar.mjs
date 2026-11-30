import { openTerrain, openFlat } from './terreno.mjs'
import { downloadGpx, parseGpx, roundTrip, trackDistance, trailNetwork } from './trazado.mjs'

const palette = ['#82f0c7', '#ffcf68', '#84cfff', '#ffb7ae', '#dbbcff', '#eee799', '#a9e987']
const number = new Intl.NumberFormat('es-PE', { maximumFractionDigits: 1 })
const distanceLabel = m => `${number.format(m / 1000)} km`
const trailLabel = route => route.wayName ? `${route.name} · ${route.wayName}` : route.name

export function composerMarkup(routes) {
  const names = routes.map(route => `<option value="${route.id}">${trailLabel(route)}</option>`).join('')
  return `<div class="compose-layout">
    <section class="map-panel panel" aria-label="Mapa regional de Áncash">
      <div class="panel-header"><h2>Mapa regional</h2>
        <div class="compose-map-controls">
          <button class="button secondary" data-compose="region">Ver región</button>
          <button class="button secondary" data-compose="fit">Centrar plan</button>
        </div>
      </div>
      <div class="terrain-panel compose-terrain">
        <div id="compose-map" role="region" aria-label="Mapa del plan"></div>
        <p class="terrain-status" role="status">Cargando mapa regional…</p>
        <p class="compose-hint" hidden></p>
        <div class="terrain-actions" role="group" aria-label="Controles del mapa">
          <button data-compose="zoom" aria-label="Acercar mapa">+</button>
          <button data-compose="out" aria-label="Alejar mapa">−</button>
          <button data-compose="rotate" aria-label="Girar mapa">↻</button>
        </div>
        <p class="map-attribution"><a href="creditos.html#satelite">Copernicus Sentinel-2 y DEM</a> · <a href="https://www.openstreetmap.org/copyright">© OpenStreetMap</a></p>
      </div>
      <div class="map-legend"><span>Senderos del catálogo y trazados de tu plan</span></div>
    </section>
    <div class="compose-side">
      <details class="panel compose-card" open>
        <summary>1. Organizar varias caminatas</summary>
        <div class="compose-body">
          <p>Agrega rutas como etapas. Entre destinos separados, planifica el traslado por separado.</p>
          <form id="stage-form" class="compose-form">
            <div class="field"><label for="stage-route">Ruta que vas a agregar</label><select id="stage-route">${names}</select></div>
            <button class="button primary">Agregar etapa</button>
          </form>
          <ol id="stage-list" aria-label="Etapas del itinerario"></ol>
          <p id="stage-total" role="status"></p>
        </div>
      </details>
      <details class="panel compose-card">
        <summary>2. Trazar por senderos conectados</summary>
        <div class="compose-body">
          <p>Elige puntos del catálogo o márcalos en el mapa. El trazado sigue las conexiones registradas.</p>
          <form id="trace-form" class="compose-form"></form>
          <div class="compose-map-controls">
            <button class="button secondary" data-compose="draw" aria-pressed="false">Marcar puntos en el mapa</button>
            <button class="button secondary" data-compose="clear" hidden>Borrar trazado</button>
          </div>
          <p id="trace-status" role="status"></p>
        </div>
      </details>
      <details class="panel compose-card">
        <summary>3. Importar o exportar para GPS</summary>
        <div class="compose-body">
          <p>Un GPX contiene las coordenadas de un recorrido. Es opcional y sirve para llevar el trazado en otra app o un reloj compatible. También puedes abrir aquí un GPX que ya tengas.</p>
          <label class="field" for="import-gpx">Abrir archivo GPX</label>
          <input id="import-gpx" type="file" accept=".gpx,application/gpx+xml">
          <p id="gpx-status" role="status"></p>
          <button class="button secondary" data-compose="export" disabled>Exportar el plan como GPX</button>
          <button class="button secondary" data-compose="remove-import" hidden>Quitar GPX importado</button>
        </div>
      </details>
    </div>
  </div>`
}

export function mountComposer(root, routes, start, signal) {
  const byId = new Map(routes.map(route => [route.id, route]))
  const destinations = routes.filter(route => route.id === route.areaId)
  const network = trailNetwork(routes)
  const locations = destinations.flatMap(route => [
    { name: route.origin, point: route.track[0] },
    { name: route.destination, point: route.track.at(-1) }
  ])
  const list = root.querySelector('#stage-list')
  const total = root.querySelector('#stage-total')
  const traceStatus = root.querySelector('#trace-status')
  const mapHint = root.querySelector('.compose-hint')
  const gpxStatus = root.querySelector('#gpx-status')
  const container = root.querySelector('#compose-map')
  let stages = []
  let trace
  let imported = []
  let points = []
  let drawing = false
  let map
  try {
    const prior = JSON.parse(localStorage.getItem('senda:etapas') || '[]')
    if (Array.isArray(prior)) stages = prior.filter(id => byId.has(id)).slice(0, routes.length)
  } catch {
    // El editor también funciona sin almacenamiento local.
  }
  const dropdown = root.querySelector('#stage-route')
  if (start && byId.has(start)) dropdown.value = start

  function tracks() {
    const entries = stages.map((id, index) => ({ track: byId.get(id).track, color: palette[index % palette.length] }))
    if (trace) entries.push({ track: trace, color: '#fff07d' })
    imported.forEach(track => entries.push({ track, color: '#f8a4df' }))
    return entries
  }

  function updateMap(fit = false) {
    const selected = tracks()
    map?.setTracks(selected, fit)
    root.querySelector('[data-compose=export]').disabled = !selected.length
    root.querySelector('[data-compose=clear]').hidden = !trace && !points.length
    root.querySelector('[data-compose=remove-import]').hidden = !imported.length
    mapHint.hidden = !drawing
    mapHint.textContent = traceStatus.textContent
  }

  function renderStages(fit = false) {
    list.innerHTML = stages.map((id, i) => {
      const route = byId.get(id)
      return `<li><span class="stage-color" style="--stage:${palette[i % palette.length]}"></span><div>
        <b>${trailLabel(route)}</b><small>${route.origin} · ${number.format(route.distance)} km ida y vuelta</small>
        <a href="#planificador/${route.id}">Ver ruta y clima</a></div>
        <button type="button" class="button secondary" data-compose="remove" data-index="${i}" aria-label="Quitar etapa ${i + 1}">Quitar</button></li>`
    }).join('')
    const km = stages.reduce((sum, id) => sum + byId.get(id).distance, 0)
    total.textContent = stages.length ? `${stages.length} ${stages.length === 1 ? 'etapa' : 'etapas'} · ${number.format(km)} km de caminata${stages.length > 1 ? ' · traslados aparte' : ''}.` : 'Todavía no agregaste etapas.'
    try { localStorage.setItem('senda:etapas', JSON.stringify(stages)) } catch { /* Modo sin almacenamiento. */ }
    updateMap(fit)
  }

  const selectOptions = locations.map((item, i) => `<option value="${i}">${item.name}</option>`).join('')
  root.querySelector('#trace-form').innerHTML = `
    <div class="field"><label for="track-start">Inicio</label><select id="track-start" required><option value="">Elige el inicio</option>${selectOptions}</select></div>
    <div class="field"><label for="track-stop">Parada opcional</label><select id="track-stop"><option value="">Sin parada</option>${selectOptions}</select></div>
    <div class="field"><label for="track-end">Destino</label><select id="track-end" required><option value="">Elige el destino</option>${selectOptions}</select></div>
    <button class="button primary">Calcular trazado</button>`

  function setTrace(stops, fit) {
    trace = network.trace(stops)
    traceStatus.textContent = trace
      ? `Trazado a pie de ${distanceLabel(trackDistance(trace))} solo de ida, sobre senderos registrados.`
      : 'No hay una conexión registrada entre esos puntos. Prueba otros puntos o organiza las rutas como etapas.'
    updateMap(fit)
  }

  function onPoint(point) {
    if (!drawing) return
    const near = network.nearest(point)
    if (!near) {
      traceStatus.textContent = 'Acércate a una de las líneas del mapa para marcar un punto del sendero.'
      updateMap()
      return
    }
    if (points.at(-1)?.join(',') === near.join(',')) return
    if (points.length >= 8) {
      traceStatus.textContent = 'El trazado admite hasta ocho puntos.'
      updateMap()
      return
    }
    if (points.length) {
      const connected = network.trace(points.concat([near]))
      if (!connected) {
        traceStatus.textContent = 'Ese punto pertenece a un sendero sin conexión cartografiada con tu trazado.'
        updateMap()
        return
      }
      trace = connected
    }
    points.push(near)
    map?.inspect(near)
    traceStatus.textContent = points.length > 1 ? `${points.length} puntos conectados · ${distanceLabel(trackDistance(trace))} de ida.` : 'Inicio marcado. Toca otro punto del sendero.'
    updateMap()
  }

  root.addEventListener('submit', event => {
    event.preventDefault()
    if (event.target.id === 'stage-form') {
      if (stages.includes(dropdown.value)) {
        total.textContent = 'Esta ruta ya está en el plan.'
        return
      }
      stages.push(dropdown.value)
      renderStages(true)
    } else {
      const stops = ['track-start', 'track-stop', 'track-end'].map(id => root.querySelector(`#${id}`).value)
        .filter(value => value !== '').map(value => locations[Number(value)].point)
      points = []
      setTrace(stops, true)
    }
  })

  root.addEventListener('click', event => {
    const button = event.target.closest('[data-compose]')
    if (!button) return
    switch (button.dataset.compose) {
      case 'fit': updateMap(true); break
      case 'region': map?.showRegion(); break
      case 'zoom': map?.zoom(1.25); break
      case 'out': map?.zoom(.8); break
      case 'rotate': map?.rotate(); break
      case 'remove':
        stages.splice(Number(button.dataset.index), 1)
        renderStages(true)
        dropdown.focus()
        break
      case 'draw':
        drawing = !drawing
        button.setAttribute('aria-pressed', drawing)
        button.textContent = drawing ? 'Terminar de marcar' : 'Marcar puntos en el mapa'
        if (drawing) {
          points = []
          trace = undefined
          traceStatus.textContent = 'Toca el sendero donde quieres empezar. Usa zoom para acercarte.'
          updateMap()
          if (matchMedia('(max-width: 850px)').matches) container.scrollIntoView({ block: 'center' })
        } else updateMap()
        break
      case 'clear':
        points = []
        trace = undefined
        traceStatus.textContent = 'Trazado borrado.'
        updateMap()
        break
      case 'remove-import':
        imported = []
        gpxStatus.textContent = 'GPX retirado del mapa.'
        updateMap()
        break
      case 'export':
        downloadGpx('plan-senda', 'Plan de senderismo en Áncash', [
          ...stages.map(id => roundTrip(byId.get(id).track)), ...(trace ? [trace] : []), ...imported
        ])
        break
    }
  })

  root.querySelector('#import-gpx').addEventListener('change', async event => {
    const input = event.target
    const [file] = input.files
    if (!file) return
    try {
      if (file.size > 2_000_000) throw new Error('El archivo GPX supera los 2 MB.')
      const response = await fetch('region.json', { signal })
      if (!response.ok) throw new Error('No se pudo leer la cobertura del mapa.')
      const { bounds } = await response.json()
      const parsed = parseGpx(await file.text(), bounds)
      if (signal.aborted) return
      imported = parsed
      gpxStatus.textContent = `${parsed.length} ${parsed.length === 1 ? 'tramo abierto' : 'tramos abiertos'} · línea rosada. El GPX conserva sus puntos originales.`
      updateMap(true)
    } catch (error) {
      if (!signal.aborted) gpxStatus.textContent = error.message
    } finally {
      input.value = ''
    }
  })

  renderStages()
  openTerrain(container, null, routes, { region: true, onPoint }).catch(() => {
    if (!signal.aborted) return openFlat(container, routes, onPoint)
  }).then(instance => {
    if (signal.aborted) {
      instance?.dispose()
      return
    }
    map = instance
    root.querySelector('.terrain-status').hidden = true
    updateMap()
  }).catch(() => {
    if (!signal.aborted) root.querySelector('.terrain-status').textContent = 'El mapa regional no está disponible.'
  })
  signal.addEventListener('abort', () => map?.dispose(), { once: true })
}
