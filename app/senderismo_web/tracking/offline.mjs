// Almacenamiento local (IndexedDB) de la excursión activa y sus posiciones, y sincronización diferida.
// El GPS funciona sin Internet; solo el envío al servidor espera a que haya conexión.

const DB_NAME = 'senda-tracking'
let dbPromise = null

function open() {
  dbPromise ??= new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 2)
    request.onupgradeneeded = event => {
      const db = request.result
      if (event.oldVersion < 1) {
        db.createObjectStore('expeditions', { keyPath: 'id' })
        const positions = db.createObjectStore('positions', { keyPath: 'id' })
        // recorded_at es ISO 8601 en UTC, así que el orden de texto es el cronológico.
        positions.createIndex('by_expedition', ['expedition_id', 'recorded_at'])
        positions.createIndex('pending', ['synced', 'recorded_at'])
      }
      if (event.oldVersion < 2) db.createObjectStore('incidents', { keyPath: 'id' })
    }
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  }).catch(error => { dbPromise = null; throw error })
  return dbPromise
}

// Ejecuta `work` en una transacción y devuelve el resultado de su petición al confirmarse.
async function run(storeName, mode, work) {
  const db = await open()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, mode)
    const request = work(tx.objectStore(storeName))
    tx.oncomplete = () => resolve(request?.result)
    tx.onabort = () => reject(tx.error)
  })
}

const between = (first, ...rest) => IDBKeyRange.bound([first, ...rest, ''], [first, ...rest, '￿'])
const strip = ({ synced, ...position }) => position

// Excursiones: { id, route_id, status: 'active' | 'paused' | 'finished', started_at, ended_at }.
export const saveExpedition = expedition => run('expeditions', 'readwrite', store => store.put(expedition))

export const getExpedition = id => run('expeditions', 'readonly', store => store.get(id)).then(e => e ?? null)

// La excursión sin terminar más reciente, para retomarla al volver a abrir la app.
export async function getActiveExpedition() {
  const all = await run('expeditions', 'readonly', store => store.getAll())
  return all.filter(e => e.status !== 'finished')
    .sort((a, b) => b.started_at.localeCompare(a.started_at))[0] ?? null
}

// Devuelve false si la posición ya estaba guardada (mismo id); no altera su estado de sincronización.
export async function savePosition(position) {
  const key = await run('positions', 'readwrite', store => {
    const request = store.add({ ...position, synced: 0 })
    request.onerror = event => { if (request.error.name === 'ConstraintError') event.preventDefault() }
    return request
  })
  return key !== undefined
}

export async function listPositions(expeditionId) {
  const stored = await run('positions', 'readonly', store => store.index('by_expedition').getAll(between(expeditionId)))
  return stored.map(strip)
}

export async function pendingPositions(limit = 100) {
  const stored = await run('positions', 'readonly', store => store.index('pending').getAll(between(0), limit))
  return stored.map(strip)
}

function markSynced(ids) {
  return run('positions', 'readwrite', store => {
    for (const id of ids) {
      const request = store.get(id)
      request.onsuccess = () => request.result && store.put({ ...request.result, synced: 1 })
    }
  })
}

// SOS: { id, expedition_id, reason, latitude, longitude, accuracy_m, battery_percent, recorded_at,
// status: 'pending' (solo local) | 'sent' | 'acknowledged' | 'closed' }.
export const saveIncident = incident => run('incidents', 'readwrite', store => store.put(incident))

export async function listLocalIncidents() {
  const all = await run('incidents', 'readonly', store => store.getAll())
  return all.sort((a, b) => a.recorded_at.localeCompare(b.recorded_at))
}

let syncing = null

// Envía las pendientes en orden cronológico, por lotes. `send(batch)` debe rechazar si el servidor no confirmó;
// el servidor debe ignorar ids repetidos, porque un lote puede reenviarse si la app se cierra a mitad.
export function syncPending(send, batchSize = 100) {
  syncing ??= (async () => {
    let sent = 0
    try {
      for (let batch; (batch = await pendingPositions(batchSize)).length;) {
        await send(batch)
        await markSynced(batch.map(p => p.id))
        sent += batch.length
      }
      return sent
    } finally {
      syncing = null
    }
  })()
  return syncing
}

// navigator.onLine solo indica que hay red, no que el servidor responda; el envío es la prueba real.
export function watchConnectivity(callback) {
  const notify = () => callback(navigator.onLine)
  addEventListener('online', notify)
  addEventListener('offline', notify)
  notify()
  return () => {
    removeEventListener('online', notify)
    removeEventListener('offline', notify)
  }
}

// Sincroniza al recuperar la conexión y reintenta cada `intervalMs` mientras haya red.
export function autoSync(send, { intervalMs = 30_000, onResult = () => {} } = {}) {
  const attempt = () => navigator.onLine &&
    syncPending(send).then(sent => onResult({ sent }), error => onResult({ error }))
  const unwatch = watchConnectivity(online => online && attempt())
  const timer = setInterval(attempt, intervalMs)
  return () => {
    unwatch()
    clearInterval(timer)
  }
}
