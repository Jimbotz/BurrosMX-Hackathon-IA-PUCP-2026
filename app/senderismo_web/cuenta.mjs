// #cuenta: una sola cuenta para Senda y AndesSAR. El rol (senderista o rescatista) decide qué ve cada uno; el de
// rescatista lo asigna el equipo de AndesSAR en Supabase (docs/GPS_BACKEND.md), nunca la propia persona.
// La ficha para el rescate solo la ven los rescatistas mientras la persona pide ayuda o su excursión está vencida.
import { loadServices } from './services/cargar.mjs'
import { mountAccount } from './tracking/tracking-ui.mjs'

const BLOOD = ['O+', 'O-', 'A+', 'A-', 'B+', 'B-', 'AB+', 'AB-']
const EXPERIENCE = { first: 'Primera vez en montaña', some: 'Algunas salidas', experienced: 'Con experiencia en montaña' }
const opts = pairs => ['<option value="">Sin indicar</option>', ...pairs.map(([key, label]) => `<option value="${key}">${label}</option>`)].join('')

export function mountCuenta(root, heading) {
  root.innerHTML = `${heading('Tu cuenta', 'Una sola cuenta para Senda y AndesSAR. El rol decide qué ves en cada sección.', 'Cuenta')}
    <div class="seguimiento seg-vista">
      <section class="seg-tarjeta seg-cuenta"><p class="eyebrow">Sesión</p><div id="cuenta"></div></section>
      <section class="seg-tarjeta" id="perfil" hidden>
        <p class="eyebrow">Tu nombre</p>
        <p class="seg-muted">Así te ven tu grupo y los rescatistas. Las misiones llevan tu nombre.</p>
        <form id="nombre" class="seg-fila"><input name="name" maxlength="60" required autocomplete="nickname" aria-label="Tu nombre"><button>Guardar</button></form>
        <p id="rol" class="seg-plan"></p>
      </section>
      <section class="seg-tarjeta" id="ficha" hidden>
        <p class="eyebrow">Ficha para el rescate</p>
        <p class="seg-muted">Opcional. Solo la ven los rescatistas mientras pides ayuda o no vuelves a tiempo.</p>
        <form class="seg-ficha"></form>
      </section>
      <p id="cuenta-aviso" class="seg-aviso" role="status"></p>
      <div class="seg-botones"><a class="button secondary" href="#inicio">Ir a Senda</a><a class="button secondary" href="#sar">Ir a AndesSAR</a></div>
    </div>`
  const $ = selector => root.querySelector(selector)
  const say = text => { $('#cuenta-aviso').textContent = text }
  let gone = false

  function fillInfo(services, info) {
    const form = $('.seg-ficha')
    form.innerHTML = `
      <label class="seg-campo">Teléfono <input name="phone" type="tel" maxlength="30" autocomplete="tel"></label>
      <label class="seg-campo">Contacto de emergencia <input name="emergency_contact_name" maxlength="80"></label>
      <label class="seg-campo">Teléfono del contacto <input name="emergency_contact_phone" type="tel" maxlength="30"></label>
      <label class="seg-campo">Grupo sanguíneo <select name="blood_type">${opts(BLOOD.map(b => [b, b]))}</select></label>
      <label class="seg-campo">Experiencia <select name="experience">${opts(Object.entries(EXPERIENCE))}</select></label>
      <label class="seg-campo">Salud: alergias, medicamentos, condiciones <textarea name="medical_notes" maxlength="300" rows="3"></textarea></label>
      <button class="principal">Guardar ficha</button>`
    for (const field of form.elements) if (field.name) field.value = info?.[field.name] ?? ''
    form.onsubmit = async event => {
      event.preventDefault()
      try {
        await services.saveEmergencyInfo(Object.fromEntries(new FormData(form)))
        say('Ficha guardada.')
      } catch (error) {
        say(`No se pudo guardar la ficha: ${error.message}`)
      }
    }
  }

  loadServices().then(loaded => {
    if (gone) return
    const services = Object.assign({}, ...Object.values(loaded))
    mountAccount($('#cuenta'), services, async (user, profile) => {
      if (gone) return
      say('')
      $('#perfil').hidden = $('#ficha').hidden = !user
      if (!user) return
      $('#nombre').elements.name.value = profile?.display_name ?? ''
      $('#rol').textContent = profile?.role === 'rescuer'
        ? 'Rol: rescatista. Ves los SOS y las excursiones vencidas en AndesSAR, y las misiones que creas quedan a tu cargo.'
        : 'Rol: senderista. Tu grupo ve tu ubicación si la compartes. Para ser rescatista, el equipo de AndesSAR asigna el rol.'
      $('#nombre').onsubmit = async event => {
        event.preventDefault()
        try {
          await services.setDisplayName($('#nombre').elements.name.value)
          say('Nombre guardado.')
        } catch (error) {
          say(`No se pudo guardar el nombre: ${error.message}`)
        }
      }
      const info = await services.getEmergencyInfo().catch(error => { say(error.message); return null })
      if (gone) return
      $('#ficha').hidden = !services.infoAvailable()
      fillInfo(services, info)
    })
  }, error => {
    console.warn('Cuentas:', error)
    if (!gone) say('Las cuentas necesitan conexión y el servidor de Senda configurado (services/config.mjs).')
  })
  return () => { gone = true }
}

// Pantalla de entrada: iniciar sesión es obligatorio para usar la app (app.js la muestra mientras no haya sesión).
export function mountLogin(root, services) {
  root.innerHTML = `<section class="seguimiento seg-vista seg-entrada">
      <p class="eyebrow">AndesGuard AI</p>
      <h1 id="page-title" tabindex="-1">Entra para continuar</h1>
      <p class="seg-muted">Una sola cuenta para Senda y AndesSAR: rutas, seguimiento GPS, SOS y misiones de rescate.</p>
      <section class="seg-tarjeta seg-cuenta"><div id="cuenta"></div></section>
      <p class="seg-muted">¿Eres rescatista? Crea tu cuenta y el equipo de AndesSAR te asigna el rol.</p>
    </section>`
  mountAccount(root.querySelector('#cuenta'), services)
}
