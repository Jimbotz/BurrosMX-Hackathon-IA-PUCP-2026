// Cuenta: formulario completo en las páginas de prueba; en la app (compact) solo la sesión y un enlace a #cuenta,
// la cuenta única de Senda y AndesSAR.
export const ROLES = { hiker: 'senderista', rescuer: 'rescatista' }

// auth: el módulo services/auth.mjs. onChange(usuario, perfil) se llama al cargar y tras cada cambio de sesión.
export function mountAccount(root, auth, onChange = () => {}, { compact = false } = {}) {
  root.innerHTML = `
    <form class="cuenta">
      <label>Nombre <input name="name" autocomplete="nickname" placeholder="solo al crear la cuenta"></label>
      <label>Correo <input name="email" type="email" autocomplete="email" required></label>
      <label>Contraseña <input name="password" type="password" autocomplete="current-password" minlength="6" required></label>
      <button>Entrar</button>
      <button type="button" name="signup">Crear cuenta</button>
    </form>
    <p class="sesion"><span></span> <button type="button" name="signout">Salir</button><a href="#cuenta" hidden>Tu cuenta</a></p>
    <p class="error-cuenta" role="alert"></p>`
  const form = root.querySelector('form')
  const session = root.querySelector('.sesion')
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

  async function run(action) {
    error.textContent = ''
    try {
      await action()
      await refresh()
    } catch (e) {
      error.textContent = e.message
    }
  }

  const field = name => form.elements[name].value.trim()
  form.onsubmit = event => {
    event.preventDefault()
    run(() => auth.signIn(field('email'), form.elements.password.value))
  }
  form.elements.signup.onclick = () => form.reportValidity() &&
    run(() => auth.signUp(field('email'), form.elements.password.value, field('name') || null))
  root.querySelector('[name=signout]').onclick = () => run(() => auth.signOut())
  refresh()
  return refresh
}
