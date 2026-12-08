// Pronóstico del modelo (3 km) en un punto, con la API meteorológica del mismo servidor (docs/WEATHER_API.md).
// Solo existe cuando la web la sirve `python app/senderismo.py`; con otro servidor la consulta falla con un mensaje.

import { apiUrl } from '../api.mjs'

export async function forecastAt(point, hours = 12, fetcher = fetch) {
  return summarize(await pointSeries(point, hours, fetcher))
}

// Respuesta completa de /api/meteo/puntos para un punto: series horarias del modelo (ia) y del GFS (gfs).
export async function pointSeries({ latitude, longitude }, hours = 12, fetcher = fetch, signal) {
  let response, data
  try {
    response = await fetcher(apiUrl('/api/meteo/puntos'), {
      method: 'POST', signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'vivo', forecast_hours: hours, points: [{ id: 'p', latitude, longitude }] }),
    })
    data = await response.json()
  } catch (error) {
    if (signal?.aborted) throw error
    throw new Error('El servicio meteorológico no está disponible en este servidor.')
  }
  if (!response.ok) throw new Error(data?.error ?? `El servicio meteorológico respondió ${response.status}.`)
  return data
}

// Resumen para quien atiende un SOS: condiciones ahora, la mínima y el viento máximo de las próximas horas.
// Usa el modelo de 3 km; fuera de su zona recurre al GFS de entrada (~27 km) y lo indica.
export function summarize({ meta, points: [point] }) {
  const source = point.coverage.ia ? 'ia' : point.coverage.gfs ? 'gfs' : null
  const hours = source ? point.series.filter(s => s[source]?.temperature_c != null && s[source].wind_speed_mps != null).map(s => ({ time: s.time, ...s[source] })) : []
  if (!hours.length) return { source: null, notice: meta.notice, warnings: point.warnings.map(w => w.message) }
  const extreme = (key, pick) => hours.reduce((a, b) => (pick(b[key], a[key]) ? b : a))
  const view = h => ({ time: h.time, temperatureC: h.temperature_c, humidityPct: h.humidity_pct, windKmh: h.wind_speed_mps * 3.6 })
  return {
    source, // 'ia' = modelo de 3 km, 'gfs' = GFS sin el modelo
    modelVersion: meta.model_version,
    stale: meta.stale,
    notice: meta.notice,
    cellElevationM: point.cells.ia?.elevation_m ?? null,
    hours: hours.length,
    now: view(hours[0]),
    coldest: view(extreme('temperature_c', (b, a) => b < a)),
    windiest: view(extreme('wind_speed_mps', (b, a) => b > a)),
    warnings: point.warnings.map(w => w.message),
  }
}
