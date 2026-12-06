// Plan de salida y aviso adelantado: lo que Senda le deja dicho a AndesSAR mientras todavía hay señal.
// El servidor marca la excursión como vencida (public.is_overdue) aunque el teléfono ya no pueda avisar.
import { PACES, walkTimes } from '../acceso.mjs'

export const RETURN_GRACE_MIN = 60     // igual que el margen de public.is_overdue
const NEAR_START_M = 1500              // más lejos de la A, se suma el transporte de ida
const BATTERY_FLOOR = 5                // % al que se considera agotada
const NOTICE_STEP_MIN = 20             // no se repite el aviso si la hora estimada cambia menos que esto

const minutes = ms => Math.round(ms / 60_000)
const sum = legs => legs.reduce((total, leg) => total + leg.min, 0)

// Vuelta prevista al inicio del sendero con el ritmo y la forma de llegar elegidos en «Tu día».
export function returnPlan({ route, access, optionIndex = 0, pace = 'normal', startedAt = new Date(), distanceToStartM = 0 }) {
  const walk = walkTimes(route, (PACES[pace] ?? PACES.normal)[2])
  const option = access?.opciones?.[optionIndex]
  const ride = option && distanceToStartM > NEAR_START_M ? sum(option.ida) : 0
  const total = ride + walk.up + (access?.descanso ?? 30) + walk.down
  return {
    expected_return_at: new Date(startedAt.getTime() + total * 60_000).toISOString(),
    plan: {
      ruta: route.id, nombre: route.name, variante: route.wayName ?? null, ritmo: PACES[pace] ? pace : 'normal',
      opcion: option?.nombre ?? null, inicio: startedAt.toISOString(), traslado_min: ride,
      subida_min: walk.up, bajada_min: walk.down, total_min: total
    }
  }
}

// Ritmo de descarga con las lecturas de la última hora. null si se está cargando o no hay datos suficientes:
// hacen falta 10 min de lecturas, o una caída rápida de 3 puntos o más (la que más importa avisar).
export function batteryForecast(samples, now = Date.now()) {
  const recent = samples.filter(sample => sample.percent != null && now - sample.t <= 3_600_000)
  if (recent.length < 3) return null
  const first = recent[0], last = recent.at(-1)
  const span = last.t - first.t, drop = first.percent - last.percent
  if (span <= 0 || drop <= 0 || (span < 10 * 60_000 && drop < 3)) return null
  const perMs = drop / span
  return { perHour: perMs * 3_600_000, percent: last.percent, emptyAt: last.t + Math.max(0, last.percent - BATTERY_FLOOR) / perMs }
}

// Hora a avisar si la batería se agotaría antes de volver; null si no hace falta o ya se avisó algo parecido.
export function batteryNotice(forecast, expectedReturnAt, lastNoticeAt = null) {
  if (!forecast || !expectedReturnAt) return null
  if (forecast.emptyAt >= Date.parse(expectedReturnAt)) return null
  if (lastNoticeAt && Math.abs(Date.parse(lastNoticeAt) - forecast.emptyAt) < NOTICE_STEP_MIN * 60_000) return null
  return new Date(forecast.emptyAt).toISOString()
}

// Misma regla que public.is_overdue, para explicar en AndesSAR por qué está vencida y desde cuándo.
export function overdue(expedition, now = Date.now()) {
  if (!expedition || expedition.status === 'finished') return null
  const grace = RETURN_GRACE_MIN * 60_000
  const back = expedition.expected_return_at && Date.parse(expedition.expected_return_at)
  const contact = expedition.expected_contact_at && Date.parse(expedition.expected_contact_at)
  const last = expedition.last_contact_at ? Date.parse(expedition.last_contact_at) : null
  if (contact && contact + grace < now && (last === null || last < contact)) {
    return { reason: 'contacto', since: contact, minutes: minutes(now - contact) }
  }
  if (back && back + grace < now) return { reason: 'vuelta', since: back, minutes: minutes(now - back) }
  return null
}
