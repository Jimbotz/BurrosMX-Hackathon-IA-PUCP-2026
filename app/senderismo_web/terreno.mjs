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

export async function openTerrain(container, route, routes, options = {}) {
  if (route && !textureInfo) {
    textureInfo = fetch('texturas/zonas.json').then(response => {
      if (!response.ok) throw new Error('No se encontró el catálogo de texturas')
      return response.json()
    }).catch(() => {
      textureInfo = undefined
      return {}
    })
  }
  const [gl, region, textures] = await Promise.all([loadLibrary(), loadRegion(), route && textureInfo])
  if (!container.isConnected) return
  const texture = textures?.[route?.areaId]
  const hasPanDetail = texture?.source?.startsWith('CBERS_4A_')
  const isSentinelRoute = route && !hasPanDetail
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
    // El encuadre en pantallas anchas necesita margen de cámara alrededor de las teselas.
    maxBounds: [[west - .52, south - .25], [east + .52, north + .25]],
    anisotropicFilterPitch: 12,
    pixelRatio: Math.min(devicePixelRatio, 2)
  })
  map.addControl(new gl.ScaleControl({ unit: 'metric' }), 'bottom-left')
  const markers = []
  const labels = []
  const endpoints = []
  const addMarker = (point, label, className, offset) => {
    const el = document.createElement('span')
    el.className = className
    el.textContent = label
    el.setAttribute('aria-hidden', 'true')
    const marker = new gl.Marker({ element: el, opacityWhenCovered: 1, offset }).setLngLat(point).addTo(map)
    markers.push(marker)
    return marker
  }
  const regional = routes.filter(item => item.id === item.areaId)

  function frame(bounds, pitch, maxZoom, padding, margin = 0) {
    // La cámara se calcula en planta para conservar ambos extremos en pantallas estrechas.
    const pad = container.clientWidth > 480 ? 52 : 34
    const view = map.cameraForBounds(bounds, { padding: padding ?? pad, bearing: 0, maxZoom })
    if (view) map.jumpTo({ ...view, zoom: view.zoom - margin, pitch, bearing: 0 })
  }

  function showRegion() {
    const bounds = new gl.LngLatBounds()
    regional.forEach(item => item.track.forEach(point => bounds.extend(point)))
    labels.forEach(marker => { marker.getElement().hidden = false })
    endpoints.forEach(marker => { marker.getElement().hidden = true })
    frame(bounds, 18, 10.5, { top: 35, bottom: 58, left: 33, right: 33 }, .34)
  }

  function fitTracks(tracks) {
    const bounds = new gl.LngLatBounds()
    tracks.forEach(track => track.forEach(point => bounds.extend(point)))
    // En Sentinel-2, limitar el acercamiento inicial y la inclinación reduce el estiramiento.
    const pitch = canZoomToRoute && !isSentinelRoute ? 40 : 28
    if (!bounds.isEmpty()) frame(bounds, pitch, isSentinelRoute ? 13.65 : 14.4)
  }
  function reset() {
    if (route && canZoomToRoute) {
      labels.forEach(marker => { marker.getElement().hidden = true })
      endpoints.forEach(marker => { marker.getElement().hidden = false })
      fitTracks([route.track])
    } else showRegion()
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
    if (texture) {
      if (hasPanDetail && options.onPanDetail) {
        map.on('sourcedata', event => {
          if (event.sourceId === 'textura-destino' && event.sourceDataType === 'content') options.onPanDetail()
        })
      }
      map.addSource('textura-destino', {
        type: 'image', url: `texturas/${route.areaId}.webp`, coordinates: texture.coordinates
      })
      map.addLayer({ id: 'textura-destino', type: 'raster', source: 'textura-destino', minzoom: 11.5,
        paint: { 'raster-fade-duration': 0 } })
    }
    const features = routes.map(item => line(item.track, {
      priority: item.id === route?.id ? 2 : item.areaId === route?.areaId ? 1 : 0
    })).sort((a, b) => a.properties.priority - b.properties.priority)
    map.addSource('senderos', { type: 'geojson', data: collection(features) })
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

    regional.forEach(item => {
      const offset = [0, item.id === 'laguna69' ? 21 : -11]
      labels.push(addMarker(item.track.at(-1), item.name, 'regional-label', offset))
    })
    if (route) {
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

  return {
    reset, showRegion,
    resize: () => map.resize(),
    rotate: () => map.setBearing(map.getBearing() + 25),
    zoom: factor => map.setZoom(map.getZoom() + (factor > 1 ? .55 : -.55)),
    inspect(point) {
      if (inspector) inspector.setLngLat(point)
      else inspector = addMarker(point, '', 'regional-pin regional-inspector')
    },
    setTracks(tracks, fit = false) {
      map.getSource('combinacion').setData(collection(tracks.map(item => line(item.track, { color: item.color }))))
      if (fit && tracks.length) fitTracks(tracks.map(item => item.track))
    },
    dispose() {
      markers.forEach(marker => marker.remove())
      map.remove()
      delete container.dataset.terrainReady
    },
  }
}

export async function openFlat(container, routes, onPoint) {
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
  const paths = tracks => tracks.map(track => track.map(([lon, lat]) => [lat, lon]))
  for (const path of paths(routes.map(route => route.track))) {
    L.polyline(path, { color: '#fffef5', weight: 3, interactive: false }).addTo(map)
  }
  const overlay = L.layerGroup().addTo(map)
  const showRegion = () => map.fitBounds(bounds, { padding: [30, 30], animate: false })
  showRegion()
  map.on('click', event => onPoint?.([event.latlng.lng, event.latlng.lat]))
  container.dataset.terrainReady = 'flat'
  let marker
  return {
    reset: showRegion, showRegion, rotate() {},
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
      if (fit && coordinates.length) map.fitBounds(coordinates.flat(), { padding: [35, 35], maxZoom: 15, animate: false })
    },
    dispose: () => map.remove()
  }
}
