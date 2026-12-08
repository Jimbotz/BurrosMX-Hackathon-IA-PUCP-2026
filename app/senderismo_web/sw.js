const CACHE = 'senda-andesguard-fusion-v27'

const STATIC = [
  './',
  'index.html',
  'estilos.css',
  'app.js',
  'plan.mjs',
  'api.mjs',
  'comparador.mjs',
  'clima.mjs',
  'mapa-base.mjs',
  'cuenta.mjs',
  'rutas.json',
  'acceso.json',
  'acceso.mjs',
  'caminos.json',
  'creditos.html',
  'region.json',
  'texturas/zonas.json',

  // AndesGuard AI
  'perfiles.mjs',
  'andesguard.css',
  'tema.css',

  // AndesSAR
  'sar/index.mjs',
  'sar/navigation.mjs',
  'sar/navigation.css',
  'sar/equipment-store.mjs',
  'sar/equipment-ui.mjs',
  'sar/operational-windows.mjs',
  'sar/operational-windows-ui.mjs',
  'sar/operational-windows.css',
  'sar/report.mjs',
  'sar/report-ui.mjs',
  'sar/export-file.mjs',
  'sar/mission-store.mjs',
  'sar/mission-ui.mjs',
  'sar/missions.css',
  'sar/search-geometry.mjs',
  'sar/search-map.mjs',
  'sar/map-interaction.mjs',
  'sar/search-map.css',
  'sar/weather-grid.mjs',
  'sar/weather-map.mjs',
  'sar/weather-map.css',
  'sar/sector-weather.mjs',
  'sar/sector-weather-ui.mjs',
  'sar/sector-weather.css',

  // Seguimiento y servicios de la rama GPS
  'tracking/prueba.html',
  'tracking/prueba.html?simular',
  'tracking/sar-prueba.html',
  'tracking/gps.mjs',
  'tracking/navigation.mjs',
  'tracking/ruta-real.mjs',
  'tracking/seguimiento.mjs',
  'tracking/offline.mjs',
  'tracking/tracking-ui.mjs',
  'tracking/sos-panel.mjs',
  'tracking/vuelta.mjs',
  'sar/sos-context.mjs',
  'sar/mission-sync.mjs',
  'services/cargar.mjs',
  'services/missions.mjs',
  'services/personas.mjs',
  'tracking/sos-panel.css',
  'tracking/seguimiento.css',
  'services/auth.mjs',
  'services/expeditions.mjs',
  'services/incidents.mjs',
  'services/routes.mjs',
  'services/supabase.mjs',
  'services/sync.mjs',
  'services/weather.mjs',
  'vendor/supabase.js',

  // PWA
  'manifest.json',
  'icono.svg',
  'icono-192.png',
  'icono-512.png',

  // Mapas
  'vendor/leaflet.js',
  'vendor/leaflet.css',
  'vendor/maplibre-gl.js',
  'vendor/maplibre-gl.css',

  // Módulos existentes
  'terreno.mjs',
  'secciones.mjs',
  'combinar.mjs',
  'trazado.mjs',

  ...[
    'laguna69',
    'churup',
    'paron',
    'pastoruri',
    'wilcacocha'
  ].flatMap(id => [
    `fotos/${id}.webp`,
    `mapas/${id}.webp`,
    `texturas/${id}.webp`
  ])
]

// Detrás de Cloudflare, .css y .js llegan con max-age de 4 h aunque el servidor mande no-cache: la caché HTTP del
// navegador daría versiones viejas mezcladas con módulos nuevos. Por eso se revalida siempre (304 si no cambió).
const fresh = url => new Request(url, { cache: 'reload' })
self.addEventListener('install', event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE)
    await cache.addAll(STATIC.map(fresh))
    // El seguimiento local funciona en instalaciones sin un proyecto configurado.
    await cache.add('services/config.mjs').catch(() => {})
    try {
      const { offline } = await (await cache.match('region.json')).json()
      await cache.addAll(offline.map(fresh))
    } catch {
      // El catálogo y los mapas de cada sendero siguen disponibles.
    }
    await self.skipWaiting()
  })())
})
self.addEventListener('activate', event => {
  event.waitUntil(caches.keys().then(keys => Promise.all(keys
    .filter(key => key.startsWith('senda-') && key !== CACHE).map(key => caches.delete(key))))
    .then(() => self.clients.claim()))
})
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url)
  if (event.request.method !== 'GET' || url.origin !== location.origin || url.pathname.startsWith('/api/')) return
  if (url.pathname.startsWith('/teselas/')) {
    event.respondWith((async () => {
      const cache = await caches.open(CACHE)
      const stored = await cache.match(event.request)
      if (stored) return stored
      try {
        const response = await fetch(event.request)
        if (response.ok) cache.put(event.request, response.clone()).catch(() => {})
        return response
      } catch {
        return new Response(null, { status: 404 })
      }
    })())
    return
  }
  event.respondWith(fetch(event.request, event.request.mode === 'navigate' ? undefined : { cache: 'no-cache' }).catch(() =>
    caches.open(CACHE).then(async cache => await cache.match(event.request) ??
      (event.request.mode === 'navigate' ? await cache.match('./') : undefined) ?? Response.error())))
})
