import {
  AmbientLight, Color, DirectionalLight, Line2, LineGeometry, LineMaterial, Mesh,
  MeshLambertMaterial, OrbitControls, OrthographicCamera, PlaneGeometry, Scene,
  SRGBColorSpace, TextureLoader, Vector3, WebGLRenderer,
} from './vendor/three.mjs'

const SIZE = 160
const EQUATOR_M = 6_378_137
const radians = value => value * Math.PI / 180
const mercator = latitude => Math.asinh(Math.tan(radians(latitude)))

async function loadGround(route) {
  const [southWest, northEast] = route.bounds
  const [south, west] = southWest
  const [north, east] = northEast
  const response = await fetch(`relieve/${route.areaId}.bin`)
  if (!response.ok) throw new Error('Relieve no disponible')
  const bytes = await response.arrayBuffer()
  if (bytes.byteLength !== SIZE * SIZE * 2) throw new Error('Relieve incompleto')
  const view = new DataView(bytes)
  const samples = Float32Array.from({ length: SIZE * SIZE }, (_, index) => view.getInt16(index * 2, true))
  const base = Math.min(...samples)
  const localScale = EQUATOR_M * Math.cos(radians((south + north) / 2))
  const width = localScale * radians(east - west)
  const northY = mercator(north)
  const depth = localScale * (northY - mercator(south))
  return { width, depth, samples, base, groundPoint(point, lift = 0) {
    const [lon, lat] = point
    const u = (lon - west) / (east - west)
    const v = (northY - mercator(lat)) * localScale / depth
    const x = u * (SIZE - 1), z = v * (SIZE - 1)
    const col = Math.min(SIZE - 2, Math.max(0, Math.floor(x)))
    const row = Math.min(SIZE - 2, Math.max(0, Math.floor(z)))
    const i = row * SIZE + col
    const dx = x - col, dz = z - row
    const top = samples[i] * (1 - dx) + samples[i + 1] * dx
    const bottom = samples[i + SIZE] * (1 - dx) + samples[i + SIZE + 1] * dx
    return new Vector3((u - .5) * width, top * (1 - dz) + bottom * dz - base + lift, (v - .5) * depth)
  } }
}

export async function openTerrain(container, route, variants) {
  const ground = await loadGround(route)
  const photo = await new TextureLoader().loadAsync(`satelite/${route.areaId}.webp`)
  if (!container.isConnected) {
    photo.dispose()
    return
  }
  let renderer
  try {
    renderer = new WebGLRenderer({ antialias: true, powerPreference: 'low-power' })
  } catch (error) {
    photo.dispose()
    throw error
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75))
  renderer.domElement.setAttribute('aria-hidden', 'true')
  renderer.domElement.className = 'terrain-canvas'
  container.append(renderer.domElement)
  photo.colorSpace = SRGBColorSpace
  photo.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy())

  const scene = new Scene()
  scene.background = new Color('#e6eee6')
  const camera = new OrthographicCamera(-1, 1, 1, -1, 1, ground.width * 8)
  const controls = new OrbitControls(camera, renderer.domElement)
  controls.maxPolarAngle = Math.PI / 2.15
  controls.minZoom = .75
  controls.maxZoom = 4
  controls.enablePan = true

  const geometry = new PlaneGeometry(ground.width, ground.depth, SIZE - 1, SIZE - 1)
  geometry.rotateX(-Math.PI / 2)
  const position = geometry.attributes.position
  ground.samples.forEach((metres, i) => position.setY(i, metres - ground.base))
  geometry.computeVertexNormals()
  scene.add(new Mesh(geometry, new MeshLambertMaterial({ map: photo })))
  scene.add(new AmbientLight('#fff9e9', 2))
  const light = new DirectionalLight('#fffaeb', 1.55)
  light.position.set(-ground.width, ground.width, -ground.depth)
  scene.add(light)

  const line = (points, color, linewidth, order) => {
    const coords = points.flatMap(point => ground.groundPoint(point, 12).toArray())
    const path = new LineGeometry().setPositions(coords)
    // El trazado se dibuja sobre su cota para que siga legible al girar el terreno.
    const material = new LineMaterial({ color, linewidth, depthTest: false, depthWrite: false })
    const trail = new Line2(path, material)
    trail.renderOrder = order
    scene.add(trail)
  }
  for (const alternative of variants) {
    if (alternative.id === route.id) continue
    line(alternative.track, '#483a1f', 5, 1)
    line(alternative.track, '#f8c465', 3, 2)
  }
  line(route.track, '#11392e', 8, 3)
  line(route.track, '#83f4cb', 4.5, 4)

  const anchors = []
  for (const [id, point] of [['A', route.track[0]], ['B', route.track.at(-1)]]) {
    const pin = document.createElement('span')
    pin.className = 'terrain-pin'
    pin.textContent = id
    pin.setAttribute('aria-hidden', 'true')
    container.append(pin)
    anchors.push({ point: ground.groundPoint(point, 55), pin })
  }
  const pointer = document.createElement('span')
  pointer.className = 'terrain-pin terrain-inspector'
  pointer.setAttribute('aria-hidden', 'true')
  pointer.hidden = true
  container.append(pointer)

  function place(pin, point) {
    const screen = point.clone().project(camera)
    pin.style.left = `${(screen.x + 1) * 50}%`
    pin.style.top = `${(1 - screen.y) * 50}%`
  }

  function draw() {
    renderer.render(scene, camera)
    anchors.forEach(({ pin, point }) => place(pin, point))
    if (inspected) place(pointer, inspected)
  }

  function reset() {
    const center = ground.groundPoint(route.track[Math.floor(route.track.length / 2)])
    const reach = Math.max(ground.width, ground.depth)
    controls.target.set(center.x * .36, center.y, center.z * .36)
    camera.position.copy(controls.target).add(new Vector3(reach * .31, reach * .43, reach * .58))
    camera.zoom = 1.13
    camera.updateProjectionMatrix()
    controls.update()
    draw()
  }

  function resize() {
    const { clientWidth: width, clientHeight: height } = container
    if (!width || !height) return
    const aspect = width / height
    const size = Math.max(ground.depth * .39, ground.width * .29 / aspect)
    camera.left = -size * aspect
    camera.right = size * aspect
    camera.top = size
    camera.bottom = -size
    camera.updateProjectionMatrix()
    renderer.setSize(width, height)
    draw()
  }

  let inspected
  const observer = new ResizeObserver(resize)
  observer.observe(container)
  controls.addEventListener('change', draw)
  resize()
  reset()
  container.dataset.terrainReady = 'true'
  return {
    reset,
    rotate() {
      controls.rotateLeft(Math.PI / 12)
    },
    zoom(factor) {
      camera.zoom = Math.max(controls.minZoom, Math.min(controls.maxZoom, camera.zoom * factor))
      camera.updateProjectionMatrix()
      draw()
    },
    inspect(point) {
      inspected = ground.groundPoint(point, 64)
      pointer.hidden = false
      place(pointer, inspected)
    },
    dispose() {
      observer.disconnect()
      controls.dispose()
      scene.traverse(item => {
        item.geometry?.dispose()
        item.material?.dispose()
      })
      photo.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      container.replaceChildren()
    },
  }
}
