const CACHE = 'senda-v2'
const STATIC = [
  './', 'index.html', 'estilos.css', 'app.js', 'plan.mjs', 'rutas.json', 'creditos.html',
  'manifest.json', 'icono.svg', 'icono-192.png', 'icono-512.png',
  'fonts/dm-sans.woff2', 'fonts/fraunces.woff2', 'vendor/leaflet.js', 'vendor/leaflet.css',
  'vendor/three.mjs', 'terreno.mjs', 'secciones.mjs', 'satelite/fuentes.json',
  ...['laguna69', 'churup', 'paron', 'wilcacocha', 'pastoruri'].flatMap(id =>
    [`fotos/${id}.webp`, `mapas/${id}.webp`, `satelite/${id}.webp`, `relieve/${id}.bin`])
]

self.addEventListener('install', event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(STATIC)).then(() => self.skipWaiting()))
})
self.addEventListener('activate', event => {
  event.waitUntil(caches.keys().then(keys => Promise.all(keys
    .filter(key => key.startsWith('senda-') && key !== CACHE).map(key => caches.delete(key))))
    .then(() => self.clients.claim()))
})
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url)
  if (event.request.method !== 'GET' || url.origin !== location.origin || url.pathname.startsWith('/api/')) return
  event.respondWith(fetch(event.request).catch(() =>
    caches.open(CACHE).then(async cache => await cache.match(event.request) ??
      (event.request.mode === 'navigate' ? await cache.match('./') : undefined) ?? Response.error())))
})
