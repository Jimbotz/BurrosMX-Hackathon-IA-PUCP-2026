import { createMissionStore, MISSION_TYPES, MISSION_STATES } from './mission-store.mjs'
import { rememberMission } from './navigation.mjs'
import { pullMissions, pushMission, deleteSharedMission } from './mission-sync.mjs'

const options = values => Object.entries(values).map(([key, label]) =>
  `<option value="${key}">${label}</option>`).join('')

export function mountMissionManager(container) {
  const root = container.querySelector('#ag-missions')
  const counter = container.querySelector('#ag-active-missions')
  const createButton = container.querySelector('#ag-create-mission')
  root.innerHTML = `
    <p class="ag-muted">Solo datos ficticios. Se guardan en este dispositivo y, con sesión de rescatista, se comparten con el equipo.</p>
    <p id="ag-mission-message" role="status" aria-live="polite"></p>
    <form class="ag-mission-form" hidden>
      <h3 id="ag-form-title">Nueva misión</h3>
      <div class="ag-mission-fields">
        <label class="ag-wide">Título de la misión<input name="title" maxlength="100" required placeholder="Ej. Simulación Laguna 69"></label>
        <label>Tipo<select name="type">${options(MISSION_TYPES)}</select></label>
        <label>Estado<select name="status">${options(MISSION_STATES)}</select></label>
        <label>Última latitud conocida<input type="number" name="latitude" min="-90" max="90" step="any" placeholder="-9.0"></label>
        <label>Última longitud conocida<input type="number" name="longitude" min="-180" max="180" step="any" placeholder="-77.6"></label>
        <label class="ag-wide">Descripción<textarea name="description" maxlength="500" rows="3" placeholder="Describe el escenario ficticio"></textarea></label>
      </div>
      <p class="ag-muted">Coordenadas WGS84 en grados decimales. Si se desconocen, deja ambos campos vacíos.</p>
      <div class="ag-mission-buttons"><button class="button primary" type="submit">Guardar misión</button><button class="button secondary" type="button" id="ag-cancel-mission">Cancelar</button></div>
    </form>
    <div class="ag-mission-list"></div>`

  const form = root.querySelector('form')
  const list = root.querySelector('.ag-mission-list')
  const message = root.querySelector('#ag-mission-message')
  const field = name => form.elements.namedItem(name)
  let editingId = null
  let store
  const notify = text => { message.textContent = text }
  const showError = error => notify(`No se pudo completar la operación: ${error.message}`)

  function openForm(mission = null) {
    form.reset()
    editingId = mission?.id ?? null
    root.querySelector('#ag-form-title').textContent = mission ? 'Editar misión' : 'Nueva misión'
    if (mission) for (const name of ['title','type','status','latitude','longitude','description']) {
      field(name).value = mission[name] ?? ''
    }
    form.hidden = false
    form.scrollIntoView({block:'start',behavior:'smooth'})
    field('title').focus({preventScroll:true})
  }
  function closeForm() {
    form.reset()
    form.hidden = true
    editingId = null
  }
  function textNode(tag, text, className = '') {
    const el = document.createElement(tag)
    el.textContent = text
    el.className = className
    return el
  }
  function button(label, handler) {
    const el = textNode('button', label, 'button secondary')
    el.type = 'button'
    el.addEventListener('click', handler)
    return el
  }
  function refresh() {
    const missions = store.list()
    if (counter) counter.textContent = String(missions.filter(m => m.status === 'active').length)
    const sectors = container.querySelector('#ag-sector-count')
    if (sectors) sectors.textContent = String(missions.reduce((n,m)=>n+(m.search_plan?.sectors?.length ?? 0),0))
    list.replaceChildren()
    if (!missions.length) {
      list.append(textNode('p','Todavía no hay misiones. Crea una para comenzar.','ag-mission-empty'))
      return
    }
    for (const mission of missions) {
      const card = document.createElement('article')
      card.className = 'ag-mission-card'
      const details = document.createElement('div')
      details.append(textNode('p',`${MISSION_TYPES[mission.type] ?? 'Otra'} · ${MISSION_STATES[mission.status] ?? 'Desconocido'}`,'ag-mission-status'))
      details.append(textNode('h3',mission.title))
      if (mission.incident_id || mission.expedition_id) details.append(textNode('p',`Ligada a ${mission.incident_id ? 'un SOS' : 'una excursión vencida'} de Senda${mission.route_id ? ` · ruta ${mission.route_id}` : ''}`,'ag-mission-status'))
      const people = [mission.subject_name && `Busca a ${mission.subject_name}`, mission.assigned_name && `A cargo de ${mission.assigned_name}`].filter(Boolean)
      if (people.length) details.append(textNode('p', people.join(' · '), 'ag-mission-people'))
      if (mission.description) details.append(textNode('p',mission.description,'ag-muted'))
      details.append(textNode('p', mission.latitude == null || mission.longitude == null
        ? 'Última ubicación: no registrada'
        : `Última ubicación: ${mission.latitude.toFixed(5)}, ${mission.longitude.toFixed(5)}`, 'ag-muted'))
      const actions = document.createElement('div')
      actions.className = 'ag-mission-buttons'
      actions.append(button('Mapa operativo',()=>{location.hash = `sar-mapa/${encodeURIComponent(mission.id)}`}),button('Editar',()=>openForm(mission)),button('Eliminar',()=>{
        if (!window.confirm('¿Eliminar esta misión local?')) return
        try {
          store.remove(mission.id)
          deleteSharedMission(mission.id)
          if (editingId === mission.id) closeForm()
          refresh()
          notify('Misión eliminada.')
        } catch (error) { showError(error) }
      }))
      card.append(details,actions)
      list.append(card)
    }
  }

  try {
    store = createMissionStore()
    refresh()
    pullMissions(store).then(synced => { if (synced) refresh() })
  } catch (error) {
    if (counter) counter.textContent = '—'
    createButton.disabled = true
    showError(error)
    return
  }
  createButton.addEventListener('click',()=>openForm())
  root.querySelector('#ag-cancel-mission').addEventListener('click',closeForm)
  form.addEventListener('submit',event=>{
    event.preventDefault()
    try {
      const wasEditing = editingId !== null
      const savedMission = store.save(Object.fromEntries(new FormData(form)),editingId)
      rememberMission(savedMission.id)
      pushMission(savedMission)
      closeForm()
      refresh()
      notify(wasEditing ? 'Misión actualizada.' : 'Misión creada.')
    } catch (error) { showError(error) }
  })
}
