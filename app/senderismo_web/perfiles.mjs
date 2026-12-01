
/**
 * AndesGuard AI
 * Selector principal de perfiles.
 */

export function renderProfiles(container) {
  container.innerHTML = `
    <section class="ag-welcome">
      <div class="ag-welcome-content">
        <p class="ag-eyebrow">
          BURROSMX · HACKATHON IA PUCP 2026
        </p>

        <h1 id="page-title" tabindex="-1">
          Explora. Previene. Rescata.
        </h1>

        <p class="ag-description">
          Inteligencia meteorológica para la planificación
          de expediciones y el apoyo a operaciones de
          búsqueda y rescate en los Andes.
        </p>

        <span class="ag-model-tag">
          Pronóstico meteorológico IA · 3 km
        </span>
      </div>

      <div class="ag-welcome-image">
        <img
          src="fotos/laguna69.webp"
          alt="Laguna 69 en la Cordillera Blanca"
        >
        <span>Áncash · Cordillera Blanca</span>
      </div>
    </section>

    <section class="ag-profile-section">
      <p class="eyebrow">ANDESGUARD AI</p>
      <h2>Selecciona tu perfil</h2>

      <p class="ag-muted">
        Accede a las herramientas correspondientes
        a tu actividad.
      </p>

      <div class="ag-profile-grid">

        <article class="ag-profile-card">
          <img
            class="ag-profile-image"
            src="fotos/churup.webp"
            alt="Paisaje de montaña en Laguna Churup"
          >

          <div class="ag-profile-content">
            <span class="ag-profile-label">SENDA</span>

            <h3>Senderista</h3>

            <p>
              Explora senderos, crea rutas y planifica
              tus excursiones con información meteorológica
              de alta resolución.
            </p>

            <ul class="ag-feature-list">
              <li>Exploración de rutas</li>
              <li>Planificación meteorológica</li>
              <li>Cartografía y terreno 3D</li>
              <li>Navegación GPS — en desarrollo</li>
            </ul>

            <a class="button primary ag-profile-button"
               href="#inicio">
              Entrar a senderismo →
            </a>
          </div>
        </article>

        <article class="ag-profile-card">
          <img
            class="ag-profile-image"
            src="fotos/pastoruri.webp"
            alt="Terreno montañoso de Pastoruri"
          >

          <div class="ag-profile-content">
            <span class="ag-profile-label ag-sar-label">
              ANDESSAR
            </span>

            <h3>Búsqueda y rescate</h3>

            <p>
              Espacio de trabajo para planificar misiones,
              analizar áreas de búsqueda y evaluar las
              condiciones meteorológicas.
            </p>

            <ul class="ag-feature-list">
              <li>Centro de operaciones SAR</li>
              <li>Planificación de misiones</li>
              <li>Análisis de sectores — en desarrollo</li>
              <li>Ventanas operativas — en desarrollo</li>
            </ul>

            <a class="button ag-sar-button ag-profile-button"
               href="#sar">
              Entrar a rescate →
            </a>
          </div>
        </article>

      </div>
    </section>

    <section class="ag-model-info">
      <div>
        <p class="eyebrow">NUESTRO MOTOR DE INTELIGENCIA</p>
        <h2>Un modelo, dos aplicaciones.</h2>
        <p class="ag-muted">
          Ambos perfiles compartirán el motor meteorológico
          desarrollado por BurrosMX.
        </p>
      </div>

      <div class="ag-resolution">
        <div>
          <strong>27 km</strong>
          <span>GFS global</span>
        </div>

        <span aria-hidden="true">→</span>

        <div>
          <strong>3 km</strong>
          <span>Modelo IA</span>
        </div>
      </div>
    </section>
  `;
}
