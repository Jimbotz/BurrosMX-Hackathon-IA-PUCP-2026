// Servidor estático mínimo para probar la app: entrega .mjs como JavaScript (python -m http.server en
// Windows no lo hace). Uso manual: node app/tests/serve.mjs [puerto]
//   → http://127.0.0.1:8000/senderismo_web/tracking/prueba.html
import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { extname, join, normalize, sep } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const APP = fileURLToPath(new URL('../', import.meta.url))
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.mjs': 'text/javascript', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.webp': 'image/webp', '.png': 'image/png', '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2', '.webmanifest': 'application/manifest+json',
}

// Sirve la carpeta app/ en 127.0.0.1. Devuelve { url, close }. hide: rutas que responden 404 (p. ej. services/config.mjs,
// para probar la app sin servidor de Supabase aunque exista la configuración local).
export function serve(port = 0, root = APP, { hide = [] } = {}) {
  const server = createServer(async (request, response) => {
    const pathname = decodeURIComponent(new URL(request.url, 'http://x').pathname)
    if (hide.includes(pathname)) return response.writeHead(404).end()
    let path = normalize(join(root, pathname))
    if (!path.startsWith(root.endsWith(sep) ? root : root + sep)) return response.writeHead(403).end()
    if (path.endsWith(sep)) path = join(path, 'index.html')
    try {
      const body = await readFile(path)
      response.writeHead(200, { 'Content-Type': TYPES[extname(path)] ?? 'application/octet-stream', 'Cache-Control': 'no-store' })
      response.end(body)
    } catch {
      response.writeHead(404).end()
    }
  })
  return new Promise(resolve => server.listen(port, '127.0.0.1', () => resolve({
    url: `http://127.0.0.1:${server.address().port}`,
    close: () => { server.closeAllConnections(); server.close() },
  })))
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { url } = await serve(Number(process.argv[2] ?? 8000))
  console.log(`Sirviendo app/ en ${url}\n  ${url}/senderismo_web/tracking/prueba.html\n  ${url}/senderismo_web/tracking/sar-prueba.html\nCtrl+C para detener.`)
}
