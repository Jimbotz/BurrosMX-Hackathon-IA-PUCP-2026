import { HUARAZ } from './acceso.mjs'
import { coverMap } from './mapa-base.mjs'

const ROAD = '#ff7a45'  // carreteras de acceso: distinto del sendero elegido (menta) y de sus variantes (ámbar)
let library
let regionInfo
let textureInfo

function loadLibrary() {
  if (!library) {
    library = new Promise((resolve, reject) => {
      const script = document.createElement('script')
      script.src = 'vendor/maplibre-gl.js'
      script.onload = () => resolve(globalThis.maplibregl)
      script.onerror = () => {
        library = undefined
        script.remove()
        reject(new Error('No se pudo abrir el mapa regional'))
      }
      document.head.append(script)
    })
  }
  return library
}

function loadRegion() {
  regionInfo ??= fetch('region.json').then(response => {
    if (!response.ok) throw new Error('No se encontró la cobertura regional')
    return response.json()
  }).catch(error => {
    regionInfo = undefined
    throw error
  })
  return regionInfo
}

const collection = features => ({ type: 'FeatureCollection', features })
const line = (track, properties) => ({
  type: 'Feature', properties,
  geometry: { type: 'LineString', coordinates: track }
})

// options: region (abrir con toda la zona), onPoint([lon, lat]) al tocar el mapa, onPick(id) al tocar un destino o un
// sendero (Planear: etiquetas como botones y sin pines A/B), onPanDetail() cuando carga la textura CBERS de detalle.
export async function openTerrain(container, route, routes, options = {}) {
  if (!textureInfo) {
    textureInfo = fetch('texturas/zonas.json').then(response => {
      if (!response.ok) throw new Error('No se encontró el catálogo de texturas')
      return response.json()
    }).catch(() => {
      textureInfo = undefined
      return {}
    })
  }
  const [gl, region, textures] = await Promise.all([loadLibrary(), loadRegion(), textureInfo])
  if (!container.isConnected) return
  const panDetail = () => textures?.[route?.areaId]?.source?.startsWith('CBERS_4A_')
  const canZoomToRoute = navigator.onLine || globalThis.Capacitor?.isNativePlatform?.()
  const [west, south, east, north] = region.bounds
  const extent = [[west, south], [east, north]]
  const tileUrl = (kind, format) => new URL(`teselas/${kind}/{z}/{x}/{y}.${format}`, document.baseURI).href
    .replaceAll('%7B', '{').replaceAll('%7D', '}')
  const raster = (kind, format, tileSize) => ({
    tiles: [tileUrl(kind, format)], tileSize, bounds: region.bounds,
    minzoom: region.minzoom, maxzoom: region.maxzoom
  })
  const map = new gl.Map({
    container,
    style: {
      version: 8,
      sources: {
        sat: { type: 'raster', ...raster('satelite', 'webp', 512) },
        dem: { type: 'raster-dem', ...raster('relieve', 'png', 256), encoding: 'terrarium' }
      },
      layers: [
        { id: 'fondo', type: 'background', paint: { 'background-color': '#d7e1d9' } },
        { id: 'satelite', type: 'raster', source: 'sat', paint: { 'raster-fade-duration': 0 } }
      ],
      terrain: { source: 'dem', exaggeration: 1.12 },
    },
    center: [(west + east) / 2, (south + north) / 2],
    zoom: 9, minZoom: region.minzoom, maxZoom: canZoomToRoute ? 16 : 9,
    minPitch: 0, maxPitch: 76,
    renderWorldCopies: false, attributionControl: false, scrollZoom: false,
    // El encuadre en pantallas anchas necesita margen de cámara alrededor de las teselas (fillWithTiles lo quita si sobra).
    maxBounds: [[west - .52, south - .25], [east + .52, north + .25]],
    anisotropicFilterPitch: 12,
    pixelRatio: Math.min(devicePixelRatio, 2)
  })
  map.addControl(new gl.ScaleControl({ unit: 'metric' }), 'bottom-left')
  const markers = []
  const labels = []
  const endpoints = []
  const addMarker = (point, label, className, offset, onClick) => {
    const el = document.createElement(onClick ? 'button' : 'span')
    el.className = className
    el.textContent = label
    if (onClick) {
      el.type = 'button'
      el.addEventListener('click', event => { event.stopPropagation(); onClick() })
    } else el.setAttribute('aria-hidden', 'true')
    const marker = new gl.Marker({ element: el, opacityWhenCovered: 1, offset }).setLngLat(point).addTo(map)
    markers.push(marker)
    return marker
  }
  const regional = routes.filter(item => item.id === item.areaId)

  // animate: los encuadres que pide la persona (centrar, ver zona, elegir destino) viajan desde la vista actual. Un salto
  // directo cambia de zoom de golpe: el satélite se vuelve a pintar entero y los pines quedan un instante en su sitio viejo.
  let framing = 0
  function frame(bounds, pitch, maxZoom, padding, margin = 0, animate = false) {
    // La cámara se calcula en planta para conservar ambos extremos en pantallas estrechas.
    const pad = container.clientWidth > 480 ? 52 : 34
    const view = map.cameraForBounds(bounds, { padding: padding ?? pad, bearing: 0, maxZoom })
    if (!view) return
    const camera = { ...view, zoom: view.zoom - margin, pitch, bearing: 0 }
    if (!animate) return map.jumpTo(camera)
    // Con relieve, MapLibre toma la altura del suelo al empezar y la corrige al llegar (freezeElevation). Si el destino
    // estaba fuera de las teselas de relieve cargadas (p. ej. desde la vista regional), la cámara llega demasiado cerca:
    // un segundo tramo corto, ya con la altura real, la deja en el encuadre pedido.
    const token = ++framing
    map.easeTo({ ...camera, duration: 700, freezeElevation: true })
    map.once('moveend', () => {
      if (token === framing && !map.isMoving() && Math.abs(map.getZoom() - camera.zoom) > .1) {
        map.easeTo({ ...camera, duration: 350, freezeElevation: true })
      }
    })
  }

  const regionBounds = () => {
    const bounds = new gl.LngLatBounds()
    regional.forEach(item => item.track.forEach(point => bounds.extend(point)))
    return bounds
  }
  // Sin fondo gris alrededor: si las teselas pueden llenar el mapa sin cortar los destinos (teléfono), no se deja alejar
  // ni salir de ellas. En pantallas anchas eso dejaría fuera varios destinos y se conserva el margen.
  function fillWithTiles() {
    if (!container.clientWidth || !container.clientHeight) return
    const a = gl.MercatorCoordinate.fromLngLat([west, north]), b = gl.MercatorCoordinate.fromLngLat([east, south])
    const cover = Math.log2(Math.max(container.clientWidth / (b.x - a.x), container.clientHeight / (b.y - a.y)) / 512)
    const fits = cover <= (map.cameraForBounds(regionBounds(), { padding: 0 })?.zoom ?? -Infinity)
    map.setMaxBounds(fits ? extent : [[west - .52, south - .25], [east + .52, north + .25]])
    map.setMinZoom(fits ? cover : region.minzoom)
  }
  fillWithTiles()
  map.on('resize', fillWithTiles)

  function showRegion(animate) {
    const bounds = regionBounds()
    labels.forEach(marker => { marker.getElement().hidden = false })
    endpoints.forEach(marker => { marker.getElement().hidden = true })
    // En planta: inclinada, el borde de arriba mira más allá de las teselas y asoma el fondo.
    // Más margen arriba: las etiquetas van sobre el punto (Parón queda cerca del borde norte).
    frame(bounds, 0, 10.5, { top: 62, bottom: 44, left: 33, right: 33 }, .34, animate)
  }

  function fitTracks(tracks, animate) {
    const bounds = new gl.LngLatBounds()
    tracks.forEach(track => track.forEach(point => bounds.extend(point)))
    // En Sentinel-2, limitar el acercamiento inicial y la inclinación reduce el estiramiento.
    const sentinel = route && !panDetail()
    const pitch = canZoomToRoute && !sentinel ? 40 : 28
    if (!bounds.isEmpty()) frame(bounds, pitch, sentinel ? 13.65 : 14.4, undefined, 0, animate)
  }
  function reset(animate) {
    if (route && canZoomToRoute) {
      if (!options.onPick) labels.forEach(marker => { marker.getElement().hidden = true })
      endpoints.forEach(marker => { marker.getElement().hidden = false })
      fitTracks([route.track], animate)
    } else showRegion(animate)
  }
  const features = () => routes.map(item => line(item.track, {
    id: item.id, priority: item.id === route?.id ? 2 : item.areaId === route?.areaId ? 1 : 0
  })).sort((a, b) => a.properties.priority - b.properties.priority)
  // Textura de detalle del destino elegido, debajo de los senderos.
  function setTexture() {
    if (map.getLayer('textura-destino')) map.removeLayer('textura-destino')
    if (map.getSource('textura-destino')) map.removeSource('textura-destino')
    const texture = textures?.[route?.areaId]
    if (!texture) return
    map.addSource('textura-destino', { type: 'image', url: `texturas/${route.areaId}.webp`, coordinates: texture.coordinates })
    map.addLayer({ id: 'textura-destino', type: 'raster', source: 'textura-destino', minzoom: 11.5,
      paint: { 'raster-fade-duration': 0 } }, ['carreteras-borde', 'bordes'].find(id => map.getLayer(id)))
  }

  let inspector
  const sceneReady = new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('El mapa tardó en cargar')), 12_000)
    map.once('style.load', () => {
      clearTimeout(timeout)
      resolve()
    })
  })
  try {
    await sceneReady
    if (!container.isConnected) {
      map.remove()
      return
    }
    if (options.onPanDetail) {
      map.on('sourcedata', event => {
        if (event.sourceId === 'textura-destino' && event.sourceDataType === 'content' && panDetail()) options.onPanDetail()
      })
    }
    setTexture()
    if (options.roads?.length) {
      // Cómo se llega: carretera desde Huaraz (sólida) y caminata hasta el inicio (punteada), debajo de los senderos.
      map.addSource('carreteras', { type: 'geojson', data: collection(options.roads.map(road => ({ type: 'Feature',
        properties: { kind: road.kind }, geometry: { type: 'LineString', coordinates: road.coords } }))) })
      const line = { type: 'line', source: 'carreteras', layout: { 'line-cap': 'round', 'line-join': 'round' } }
      map.addLayer({ ...line, id: 'carreteras-borde', filter: ['==', ['get', 'kind'], 'vehiculo'],
        paint: { 'line-color': '#3a1a0c', 'line-width': ['interpolate', ['linear'], ['zoom'], 8, 3.5, 13, 7] } })
      map.addLayer({ ...line, id: 'carreteras', filter: ['==', ['get', 'kind'], 'vehiculo'],
        paint: { 'line-color': ROAD, 'line-width': ['interpolate', ['linear'], ['zoom'], 8, 2, 13, 4.5] } })
      map.addLayer({ ...line, id: 'carreteras-pie', filter: ['==', ['get', 'kind'], 'pie'], layout: { 'line-cap': 'butt' },
        paint: { 'line-color': ROAD, 'line-width': 2.5, 'line-dasharray': [2, 1.5] } })
      // Debajo del punto: en la vista regional, Wilcacocha (a 6 km) tiene su etiqueta encima de Huaraz.
      addMarker(HUARAZ, 'Huaraz', 'regional-label town-label', [0, 40])
    }
    map.addSource('senderos', { type: 'geojson', data: collection(features()) })
    map.addSource('combinacion', { type: 'geojson', data: collection([]) })
    map.addLayer({ id: 'bordes', type: 'line', source: 'senderos',
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': '#18382f', 'line-width': ['match', ['get', 'priority'], 2, 8, 1, 5, 4] } })
    map.addLayer({ id: 'senderos', type: 'line', source: 'senderos',
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: {
        'line-color': ['match', ['get', 'priority'], 2, '#88f8cb', 1, '#ffca72', '#e4ece4'],
        'line-width': ['match', ['get', 'priority'], 2, 5, 1, 3, 2],
        'line-opacity': ['match', ['get', 'priority'], 0, .82, 1]
      } })
    map.addLayer({ id: 'bordes-plan', type: 'line', source: 'combinacion',
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': '#162b26', 'line-width': 9 } })
    map.addLayer({ id: 'combinacion', type: 'line', source: 'combinacion',
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': ['get', 'color'], 'line-width': 5 } })

    if (options.onPick) {
      // Senderos tocables: una franja invisible de 22 px alrededor de cada línea, más fácil de acertar con el dedo.
      map.addLayer({ id: 'senderos-toque', type: 'line', source: 'senderos', layout: { 'line-cap': 'round' },
        paint: { 'line-width': 22, 'line-opacity': 0 } })
      map.on('click', 'senderos-toque', event => options.onPick(event.features[0].properties.id))
      map.on('mouseenter', 'senderos-toque', () => { map.getCanvas().style.cursor = 'pointer' })
      map.on('mouseleave', 'senderos-toque', () => { map.getCanvas().style.cursor = '' })
    }
    regional.forEach(item => {
      const offset = [0, item.id === 'laguna69' ? 21 : -11]
      // Una ruta cerrada (options.closed) lo dice en el mapa: no tiene carretera dibujada y si no, parece un error.
      const closed = options.closed?.has(item.id)
      const marker = addMarker(item.track.at(-1), closed ? `${item.name} · cerrada` : item.name,
        `regional-label${closed ? ' is-closed' : ''}`, offset, options.onPick && (() => options.onPick(item.id)))
      marker.areaId = item.id
      labels.push(marker)
    })
    if (route && !options.onPick) {
      endpoints.push(addMarker(route.track[0], 'A', 'regional-pin'))
      endpoints.push(addMarker(route.track.at(-1), 'B', 'regional-pin'))
    }
    map.on('idle', () => {
      for (const marker of markers) marker.setLngLat(marker.getLngLat())
    })
    map.on('click', event => options.onPoint?.(event.lngLat.toArray()))
    if (options.region) showRegion()
    else reset()
    container.dataset.terrainReady = 'true'
  } catch (error) {
    map.remove()
    throw error
  }

  const markSelected = () => labels.forEach(marker => marker.getElement().classList.toggle('is-selected', marker.areaId === route?.areaId))
  markSelected()
  return {
    reset, showRegion,
    // Cambia el destino resaltado sin volver a crear el mapa y viaja hasta él.
    select(next) {
      route = next
      map.getSource('senderos').setData(collection(features()))
      setTexture()
      markSelected()
      if (route) fitTracks([route.track], true)
    },
    resize: () => map.resize(),
    rotate: () => map.setBearing(map.getBearing() + 25),
    zoom: factor => map.setZoom(map.getZoom() + (factor > 1 ? .55 : -.55)),
    inspect(point) {
      if (inspector) inspector.setLngLat(point)
      else inspector = addMarker(point, '', 'regional-pin regional-inspector')
    },
    setTracks(tracks, fit = false) {
      map.getSource('combinacion').setData(collection(tracks.map(item => line(item.track, { color: item.color }))))
      if (fit && tracks.length) fitTracks(tracks.map(item => item.track), true)
    },
    dispose() {
      markers.forEach(marker => marker.remove())
      map.remove()
      delete container.dataset.terrainReady
    },
  }
}

export async function openFlat(container, routes, onPoint, roads = []) {
  const region = await loadRegion()
  if (!container.isConnected) return
  const [west, south, east, north] = region.bounds
  const bounds = [[south, west], [north, east]]
  const map = L.map(container, {
    zoomControl: false, scrollWheelZoom: false,
    maxZoom: navigator.onLine ? 16 : 10
  })
  map.attributionControl.setPrefix(false)
  L.tileLayer('teselas/satelite/{z}/{x}/{y}.webp', {
    bounds, tileSize: 512, zoomOffset: -1, minNativeZoom: region.minzoom + 1,
    maxNativeZoom: region.maxzoom + 1, noWrap: true
  }).addTo(map)
  L.control.scale({ imperial: false }).addTo(map)
  coverMap(map, bounds)
  const paths = tracks => tracks.map(track => track.map(([lon, lat]) => [lat, lon]))
  for (const road of roads) {
    L.polyline(paths([road.coords])[0], { color: ROAD, weight: road.kind === 'pie' ? 2.5 : 4, dashArray: road.kind === 'pie' ? '6 5' : null, interactive: false }).addTo(map)
  }
  for (const path of paths(routes.map(route => route.track))) {
    L.polyline(path, { color: '#fffef5', weight: 3, interactive: false }).addTo(map)
  }
  const overlay = L.layerGroup().addTo(map)
  const showRegion = animate => map.fitBounds(bounds, { padding: [30, 30], animate: !!animate })
  showRegion()
  map.on('click', event => onPoint?.([event.latlng.lng, event.latlng.lat]))
  container.dataset.terrainReady = 'flat'
  let marker
  return {
    reset: showRegion, showRegion, rotate() {},
    select: route => route && map.fitBounds(route.track.map(([lon, lat]) => [lat, lon]), { padding: [35, 35], maxZoom: 14 }),
    resize: () => map.invalidateSize(),
    zoom: factor => map.setZoom(map.getZoom() + (factor > 1 ? 1 : -1)),
    inspect([lon, lat]) {
      if (marker) marker.setLatLng([lat, lon])
      else marker = L.circleMarker([lat, lon], { color: '#fff07d', radius: 6 }).addTo(map)
    },
    setTracks(tracks, fit = false) {
      overlay.clearLayers()
      const coordinates = paths(tracks.map(item => item.track))
      coordinates.forEach((path, i) => L.polyline(path, { color: tracks[i].color, weight: 5, interactive: false }).addTo(overlay))
      if (fit && coordinates.length) map.fitBounds(coordinates.flat(), { padding: [35, 35], maxZoom: 15 })
    },
    dispose: () => map.remove()
  }
}
