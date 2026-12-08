// Cuenta: formulario completo (inicio de sesión de la app, #cuenta y las páginas de prueba) o, en compact, solo la
// sesión y un enlace a #cuenta. Una sola cuenta sirve para Senda y AndesSAR.
export const ROLES = { hiker: 'senderista', rescuer: 'rescatista' }

// Mensajes de Supabase Auth en palabras de la app; los demás se muestran tal cual.
const ERRORS = [
  [/invalid login credentials/i, 'Correo o contraseña incorrectos.'],
  [/email not confirmed/i, 'Tu correo aún no está confirmado: abre el enlace que te enviamos (revisa también spam).'],
  [/already registered/i, 'Ese correo ya tiene cuenta: escribe tu contraseña y pulsa Entrar.'],
  [/password should be at least/i, 'La contraseña debe tener al menos 6 caracteres.'],
  [/rate limit|too many/i, 'Demasiados intentos seguidos: espera un minuto y vuelve a probar.'],
  [/provider is not enabled|unsupported provider/i, 'El inicio con Google todavía no está activado en el servidor.'],
  [/failed to fetch|network/i, 'Sin conexión con el servidor. Revisa tu internet.'],
]
export const authMessage = error => ERRORS.find(([pattern]) => pattern.test(error?.message ?? ''))?.[1] ?? error?.message ?? String(error)

// auth: el módulo services/auth.mjs. onChange(usuario, perfil) se llama al cargar y tras cada cambio de sesión.
export function mountAccount(root, auth, onChange = () => {}, { compact = false } = {}) {
  root.innerHTML = `
    <form class="cuenta">
      <label>Nombre <input name="name" autocomplete="nickname" placeholder="solo al crear la cuenta"></label>
      <label>Correo <input name="email" type="email" autocomplete="email" required></label>
      <label>Contraseña <input name="password" type="password" autocomplete="current-password" minlength="6" required></label>
      <button>Entrar</button>
      <button type="button" name="signup">Crear cuenta</button>
      <button type="button" name="google" class="cuenta-google" hidden>Continuar con Google</button>
    </form>
    <p class="sesion"><span></span> <button type="button" name="signout">Salir</button><a href="#cuenta" hidden>Tu cuenta</a></p>
    <p class="estado-cuenta" role="status"></p>
    <p class="error-cuenta" role="alert"></p>`
  const form = root.querySelector('form')
  const session = root.querySelector('.sesion')
  const status = root.querySelector('.estado-cuenta')
  const error = root.querySelector('.error-cuenta')

  async function refresh() {
    const user = await auth.currentUser()
    let profile = null
    try { profile = user && await auth.getProfile() } catch { /* sin conexión: se usa la sesión guardada */ }
    form.hidden = compact || Boolean(user)
    session.hidden = !compact && !user
    session.querySelector('[name=signout]').hidden = compact
    session.querySelector('a').hidden = !compact
    session.querySelector('a').textContent = user ? 'Tu cuenta' : 'Entrar o crear cuenta'
    session.querySelector('span').textContent = user
      ? `Sesión: ${profile?.display_name ?? user.email} (${profile ? ROLES[profile.role] : 'rol sin verificar, sin conexión'})`
      : compact ? 'Sin sesión.' : ''
    onChange(user, profile)
  }

  // Cada acción dice qué está pasando y cómo terminó: sin esto, «Crear cuenta» parecía no hacer nada.
  async function run(working, action) {
    error.textContent = ''
    status.textContent = working
    const buttons = root.querySelectorAll('button')
    buttons.forEach(button => { button.disabled = true })
    try {
      status.textContent = (await action()) ?? ''
      await refresh()
    } catch (e) {
      status.textContent = ''
      error.textContent = authMessage(e)
    } finally {
      buttons.forEach(button => { button.disabled = false })
    }
  }

  const field = name => form.elements[name].value.trim()
  form.onsubmit = event => {
    event.preventDefault()
    run('Entrando…', async () => {
      await auth.signIn(field('email'), form.elements.password.value)
      return 'Sesión iniciada.'
    })
  }
  form.elements.signup.onclick = () => form.reportValidity() && run('Creando tu cuenta…', async () => {
    const email = field('email')
    const { user, session: started } = await auth.signUp(email, form.elements.password.value, field('name') || null)
    // Supabase no dice si el correo ya existía (para no revelarlo): devuelve un usuario sin identidades.
    if (user && !user.identities?.length) throw new Error('User already registered')
    return started ? 'Cuenta creada. ¡Bienvenido!'
      : `Cuenta creada. Te enviamos un correo a ${email}: ábrelo para confirmarla (revisa también spam) y luego pulsa Entrar.`
  })
  form.elements.google.onclick = () => run('Abriendo Google…', () => auth.signInWithGoogle().then(() => 'Abriendo Google…'))
  auth.googleAvailable?.().then(ok => { form.elements.google.hidden = !ok }, () => {})
  root.querySelector('[name=signout]').onclick = () => run('Cerrando sesión…', async () => {
    await auth.signOut()
    return 'Sesión cerrada.'
  })
  refresh()
  return refresh
}
