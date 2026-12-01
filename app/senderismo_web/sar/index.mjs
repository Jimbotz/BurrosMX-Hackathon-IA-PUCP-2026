import { mountMissionManager } from './mission-ui.mjs'
/**
 * AndesSAR
 * Módulo de búsqueda y rescate.
 */

export function renderSarHome(container) {
  container.innerHTML = `
    <section class="ag-sar-hero">
      <div>
        <p class="ag-eyebrow">
          ANDESGUARD AI / ANDESSAR
        </p>

        <h1 id="page-title" tabindex="-1">
          Centro de operaciones
        </h1>

        <p>
          Planificación y apoyo meteorológico para
          operaciones de búsqueda y rescate.
        </p>

        <span class="ag-model-tag">
          Prototipo en desarrollo
        </span>
      </div>
    </section>

    <section class="ag-dashboard-stats">

      <article class="ag-stat">
        <span>Misiones activas</span>
        <strong id="ag-active-missions">0</strong>
        <small>Misiones actualmente en curso</small>
      </article>

      <article class="ag-stat">
        <span>Incidentes SOS</span>
        <strong>—</strong>
        <small>Servicio sin conectar</small>
      </article>

      <article class="ag-stat">
        <span>Sectores de búsqueda</span>
        <strong id="ag-sector-count">0</strong>
        <small>Sectores guardados localmente</small>
      </article>

      <article class="ag-stat">
        <span>Motor meteorológico</span>
        <strong>IA</strong>
        <small>Capas en mapa · API pendiente</small>
      </article>

    </section>

    <section class="ag-sar-actions">
      <p class="eyebrow">HERRAMIENTAS OPERATIVAS</p>
      <h2>Planifica tu operación</h2>

      <div class="ag-action-grid">

        <article class="ag-action-card">
          <span class="ag-action-number">01</span>

          <h3>Crear misión</h3>

          <p>
            Registra información sobre un incidente
            y establece los objetivos de búsqueda.
          </p>

          <button
            type="button"
            class="button primary"
            id="ag-create-mission"
          >
            + Nueva misión
          </button>
        </article>

        <article class="ag-action-card">
          <span class="ag-action-number">02</span>
          <h3>Mapa operativo</h3>
          <p>
            Explora el terreno y delimita las áreas
            de búsqueda y sus respectivos sectores.
          </p>
          <a class="button secondary" href="#sar-mapa">Abrir mapa operativo →</a>
        </article>

        <article class="ag-action-card">
          <span class="ag-action-number">03</span>
          <h3>Análisis meteorológico</h3>
          <p>Consulta capas de temperatura, humedad y viento. El análisis por sector se integrará posteriormente.</p>
          <a class="button secondary" href="#sar-meteo">Consultar capas →</a>
        </article>

        <article class="ag-action-card">
          <span class="ag-action-number">04</span>
          <h3>Ventanas operativas</h3>
          <p>
            Compara intervalos meteorológicos según
            los límites definidos por cada equipo.
          </p>
          <small>Integración pendiente</small>
        </article>

      </div>
    </section>

    <section
      id="ag-missions"
      class="ag-missions"
      aria-label="Gestión de misiones"
    ></section>

    <aside class="ag-notice">
      <strong>Alcance del prototipo</strong>
      <p>
        Esta interfaz no está conectada con servicios
        oficiales de emergencia. Las estimaciones
        meteorológicas serán herramientas de apoyo
        y no garantías de seguridad operativa.
      </p>
    </aside>

    <div class="ag-back">
      <a href="#perfiles" class="button secondary">
        ← Cambiar perfil
      </a>
    </div>
  `;
  mountMissionManager(container);
}
