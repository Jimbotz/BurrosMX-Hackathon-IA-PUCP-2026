const radians = value => value * Math.PI / 180

export function metres([a, b], [c, d]) {
  const lat = radians(d - b), lon = radians(c - a)
  const h = Math.sin(lat / 2) ** 2 + Math.cos(radians(b)) * Math.cos(radians(d)) * Math.sin(lon / 2) ** 2
  return 12_742_017.6 * Math.asin(Math.sqrt(Math.min(1, h)))
}

export function trackDistance(track) {
  return track.slice(1).reduce((sum, point, index) => sum + metres(track[index], point), 0)
}

// Coinciden los nodos del trazado extraído. Los círculos cercanos no crean enlaces.
export function trailNetwork(routes) {
  const nodes = new Map()
  const byPoint = new WeakMap()
  const nodeFor = (point, id = point.join(',')) => {
    if (!nodes.has(id)) nodes.set(id, { point, edges: new Map() })
    const node = nodes.get(id)
    byPoint.set(point, node)
    return node
  }
  for (const route of routes) {
    const path = route.track.map((point, i) => nodeFor(point, route.osmNodes?.[i]))
    path.slice(1).forEach((node, i) => {
      const previous = path[i]
      if (previous === node) return
      const cost = metres(previous.point, node.point)
      node.edges.set(previous, cost)
      previous.edges.set(node, cost)
    })
  }

  function nearest(point, threshold = 180) {
    let best
    for (const node of nodes.values()) {
      const d = metres(point, node.point)
      if (d < threshold) {
        threshold = d
        best = node.point
      }
    }
    return best
  }

  function segment(origin, destination) {
    const first = byPoint.get(origin), last = byPoint.get(destination)
    if (!first || !last) return null
    const queue = [first], cost = new Map([[first, 0]]), from = new Map()
    while (queue.length) {
      queue.sort((a, b) => cost.get(b) - cost.get(a))
      const node = queue.pop()
      if (node === last) {
        const path = [node.point]
        for (let parent = from.get(node); parent; parent = from.get(parent)) path.push(parent.point)
        return path.reverse()
      }
      for (const [other, weight] of node.edges) {
        const total = cost.get(node) + weight
        if (total < (cost.get(other) ?? Infinity)) {
          cost.set(other, total)
          from.set(other, node)
          if (!queue.includes(other)) queue.push(other)
        }
      }
    }
    return null
  }

  return { nearest, trace(stops) {
    const track = stops.slice(0, 1)
    for (let i = 1; i < stops.length; i++) {
      const path = segment(stops[i - 1], stops[i])
      if (!path) return null
      track.push(...path.slice(1))
    }
    return track.length > 1 ? track : null
  } }
}

export const roundTrip = track => track.concat(track.slice(0, -1).reverse())

export function exportGpx(name, tracks) {
  const safeName = name.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
  const segments = tracks.map(track => `<trkseg>\n${track.map(([lon, lat]) =>
    `<trkpt lat="${lat}" lon="${lon}"/>`).join('\n')}\n</trkseg>`).join('\n')
  return `<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="Senda · BurrosMX" xmlns="http://www.topografix.com/GPX/1/1">
<metadata><link href="https://www.openstreetmap.org/copyright"><text>© OpenStreetMap</text></link></metadata>
<trk><name>${safeName}</name>
${segments}
</trk></gpx>`
}

export function downloadGpx(filename, title, tracks) {
  const url = URL.createObjectURL(new Blob([exportGpx(title, tracks)], { type: 'application/gpx+xml' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `${filename}.gpx`
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1_000)
}

export function parseGpx(text, bounds) {
  const document = new DOMParser().parseFromString(text, 'application/xml')
  if (document.doctype || document.querySelector('parsererror') || document.documentElement.localName !== 'gpx') {
    throw new Error('El archivo no tiene un formato GPX válido.')
  }
  const [west, south, east, north] = bounds
  const groups = [
    ...[...document.getElementsByTagNameNS('*', 'trkseg')].map(group => group.getElementsByTagNameNS('*', 'trkpt')),
    ...[...document.getElementsByTagNameNS('*', 'rte')].map(group => group.getElementsByTagNameNS('*', 'rtept')),
  ]
  if (groups.reduce((count, group) => count + group.length, 0) > 10_000) {
    throw new Error('El GPX supera el límite de 10.000 puntos.')
  }
  const tracks = groups.filter(group => group.length > 1).map(group => [...group].map(node => {
    const lon = Number(node.getAttribute('lon') ?? NaN), lat = Number(node.getAttribute('lat') ?? NaN)
    if (!Number.isFinite(lon) || !Number.isFinite(lat) || Math.abs(lon) > 180 || Math.abs(lat) > 90) {
      throw new Error('El GPX incluye un punto geográfico inválido.')
    }
    if (lon < west || lon > east || lat < south || lat > north) {
      throw new Error('Hay puntos fuera de la cobertura 3D de Senda en Áncash.')
    }
    return [lon, lat]
  }))
  if (!tracks.length) throw new Error('El GPX debe contener un tramo de al menos dos puntos.')
  return tracks
}
