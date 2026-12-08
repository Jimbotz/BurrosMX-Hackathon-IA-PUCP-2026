// Que el contenido (satélite, relieve o celdas del pronóstico) llene el mapa de Leaflet: no se puede alejar ni mover más
// allá de `bounds`, así no aparece el fondo gris alrededor. Solo si llenar deja ver casi toda la zona (teléfono, mapa
// vertical); en un mapa muy apaisado se vería una franja, y entonces se muestra entera como siempre. Se recalcula al
// cambiar el tamaño (girar el teléfono, abrir un panel). Llamarla otra vez cambia el recuadro.
const MAX_CROP_ZOOM = .6  // 2^-.6 ≈ 66 %: lo mínimo de la zona que debe quedar a la vista al llenar

export function coverMap(map, bounds) {
  const first = !map.coverBounds
  map.coverBounds = globalThis.L.latLngBounds(bounds)
  map.options.maxBoundsViscosity = 1
  const cover = () => {
    const size = map.getSize()
    if (!size.x || !size.y) return
    // Recorte por forma (mapa frente a zona), sin el redondeo de zoomSnap: con saltos enteros, llenar y encajar
    // difieren en 1 aunque el recorte real sea pequeño.
    const zone = map.project(map.coverBounds.getNorthEast(), 0).subtract(map.project(map.coverBounds.getSouthWest(), 0))
    const fills = Math.abs(Math.log2((size.x / Math.abs(zone.x)) / (size.y / Math.abs(zone.y)))) <= MAX_CROP_ZOOM
    const fill = map.getBoundsZoom(map.coverBounds, true), fit = map.getBoundsZoom(map.coverBounds)
    map.setMaxBounds(fills ? map.coverBounds : map.coverBounds.pad(.12))
    map.setMinZoom(fills ? fill : fit - .5)
  }
  if (first) map.on('resize', cover)
  cover()
  return map
}
