/**
 * AndesGuard AI
 * Selector principal de perfiles.
 */

const profile = (href, image, alt, label, title, text, extra = '') => `
  <a class="ag-profile-card ag-profile-option${extra}" href="${href}">
    <img class="ag-profile-image" src="${image}" alt="${alt}">
    <span class="ag-profile-content">
      <span class="ag-profile-label">${label}</span>
      <strong class="ag-profile-title">${title}</strong>
      <span class="ag-profile-text">${text}</span>
    </span>
    <svg class="icon" aria-hidden="true"><use href="#i-arrow"/></svg>
  </a>`

export function renderProfiles(container) {
  container.innerHTML = `
    <section class="ag-welcome">
      <div class="ag-welcome-content">
        <p class="ag-eyebrow">BurrosMX · Áncash</p>
        <h1 id="page-title" tabindex="-1">Explora. Previene. Rescata.</h1>
        <p class="ag-description">Pronóstico de montaña a 3 km con IA.</p>
      </div>
    </section>

    <section class="ag-profile-section" aria-labelledby="ag-profile-heading">
      <h2 id="ag-profile-heading">Elige tu perfil</h2>
      <div class="ag-profile-grid">
        ${profile('#inicio', 'fotos/churup.webp', 'Laguna Churup', 'Senda', 'Senderista', 'Rutas, mejor hora para salir y GPS.')}
        ${profile('#sar', 'fotos/pastoruri.webp', 'Nevado Pastoruri', 'AndesSAR', 'Búsqueda y rescate', 'SOS, misiones y clima por sector.', ' ag-profile-sar')}
      </div>
    </section>

    <a class="ag-model-info" href="#cuenta">
      <span>Una sola cuenta para las dos: senderista o rescatista</span>
      <span class="ag-model-link">Tu cuenta →</span>
    </a>
    <a class="ag-model-info" href="#modelo">
      <div class="ag-resolution">
        <div><strong>27 km</strong><span>GFS global</span></div>
        <span aria-hidden="true">→</span>
        <div><strong>3 km</strong><span>Modelo BurrosMX</span></div>
      </div>
      <span class="ag-model-link">Cómo funciona →</span>
    </a>
  `
}
