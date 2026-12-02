import {createEquipmentStore,TYPES} from './equipment-store.mjs'
import {createMissionStore} from './mission-store.mjs'
import {resolveMission,rememberMission} from './navigation.mjs'
import {REGION} from './search-geometry.mjs'
import {horizon,analyzeWindows,SOURCES,VARS} from './operational-windows.mjs'
import {captureEvaluation} from './report.mjs'
const fmt=new Intl.DateTimeFormat('es-PE',{timeZone:'America/Lima',dateStyle:'short',timeStyle:'short'})
const labels={compatible:'Compatible',outside:'Fuera de límites',unknown:'No evaluable'}, names={temperature_c:'Temperatura',humidity_pct:'Humedad',wind_speed_mps:'Viento'}
const units={temperature_c:'°C',humidity_pct:'%',wind_speed_mps:'m/s'}
const time=t=>fmt.format(new Date(t))
const number=v=>Number.isFinite(v)?v.toFixed(1):'—'
export function mountOperationalWindows(container){
  container.innerHTML=`<section class="ag-sar-page ag-ops"><p class="eyebrow">ANDESSAR · PLANIFICACIÓN</p><h1 id="page-title" tabindex="-1">Ventanas operativas</h1><p class="ag-muted">Compara muestras horarias IA y GFS sobre un sector guardado según los límites definidos para un equipo. No es una autorización para operar.</p><section class="panel ag-ops-panel"><div class="ag-ops-fields"><label>Misión<select id="ag-o-mission"></select></label><label>Sector<select id="ag-o-sector"></select></label><label>Equipo<select id="ag-o-equipment"></select></label><label>Datos<select id="ag-o-mode"><option value="vivo">Pronóstico actual</option><option value="historico">Histórico · 15 julio 2024</option><option value="demo">Demostración sintética</option></select></label></div><p id="ag-o-profile"></p><a class="button secondary" href="#sar-equipos">Gestionar perfiles de equipos</a><a class="button secondary" id="ag-o-map" href="#sar-mapa">Editar sectores en mapa</a><p id="ag-o-mode-note" class="ag-muted"></p><div class="ag-ops-actions"><button class="button primary" id="ag-o-run" type="button">Evaluar 24 horas</button><button class="button secondary" id="ag-o-cancel" type="button" disabled>Cancelar consulta</button></div><p role="status" id="ag-o-status" aria-live="polite"></p><progress id="ag-o-progress" max="144" value="0" hidden></progress></section><section id="ag-o-result" class="ag-ops-result" aria-label="Resultados"></section><aside class="ag-notice"><strong>Alcance de la evaluación</strong><p>Se emplean extremos de las celdas modeladas que intersectan el sector y cobertura válida de al menos 99.99%. No se evalúan ráfagas, viento a altura de vuelo, visibilidad, precipitación, terreno, autonomía ni riesgos médicos. Las horas compatibles son muestras discretas, no una garantía de condiciones continuas. Los datos sintéticos o históricos no son pronósticos actuales.</p></aside></section>`
  const $=id=>container.querySelector('#'+id),mission=$('ag-o-mission'),sector=$('ag-o-sector'),equipment=$('ag-o-equipment'),mode=$('ag-o-mode'),result=$('ag-o-result'),status=$('ag-o-status'),progress=$('ag-o-progress'),run=$('ag-o-run'),cancel=$('ag-o-cancel');let missions=[],profiles=[],controller,serial=0,disposed=false
  function options(el,items,label){el.replaceChildren();for(const item of items){const opt=document.createElement('option');opt.value=item.id;opt.textContent=label(item);el.append(opt)}el.disabled=!items.length}
  const selectedMission=()=>missions.find(m=>m.id===mission.value),selectedSector=()=>selectedMission()?.search_plan?.sectors?.find(s=>s.id===sector.value),selectedProfile=()=>profiles.find(p=>p.id===equipment.value)
  function clear(message=''){serial++;controller?.abort();controller=null;result.replaceChildren();progress.hidden=true;progress.value=0;cancel.disabled=true;run.disabled=!selectedSector()||!selectedProfile();status.textContent=message}
  function update(){const p=selectedProfile();$('ag-o-profile').textContent=p?`${TYPES[p.type]} · ${p.tmin} a ${p.tmax} °C · HR ≤ ${p.humidity}% · viento ≤ ${p.wind} m/s`:'Crea un perfil de equipo para comenzar.';$('ag-o-mode-note').textContent=mode.value==='demo'?'DEMO · datos artificiales, no usar operativamente.':mode.value==='historico'?'Datos históricos, no actuales.':'Requiere un backend meteorológico conectado. No se sustituye por simulación.';clear(!selectedSector()?'Guarda un área con sectores desde el mapa.':!p?'Selecciona o crea un perfil.':'Listo para evaluar.')}
  function changeMission(){const m=selectedMission();if(m)rememberMission(m.id);options(sector,m?.search_plan?.sectors??[],s=>`${s.id} · ${s.area_km2.toFixed(3)} km²`);$('ag-o-map').href=m?`#sar-mapa/${encodeURIComponent(m.id)}`:'#sar-mapa';update()}
  try{missions=createMissionStore().list();profiles=createEquipmentStore().list();options(mission,missions,m=>m.title);options(equipment,profiles,p=>`${p.name} · ${TYPES[p.type]}`);if(missions.length)mission.value=resolveMission(missions);changeMission()}catch(e){clear('No se pudo leer el almacenamiento: '+e.message)}
  mission.onchange=changeMission;for(const el of [sector,equipment,mode])el.onchange=update
  cancel.onclick=()=>clear('Consulta cancelada.');
  function add(parent,tag,text,cls){const el=document.createElement(tag);el.textContent=text;if(cls)el.className=cls;parent.append(el);return el}
  function render(data,context){result.replaceChildren();const head=add(result,'section','','panel ag-ops-panel');add(head,'h2','Resultado de la evaluación');add(head,'p',`${context.mode==='demo'?'DEMO · DATOS SINTÉTICOS':context.mode==='historico'?'HISTÓRICO · NO ACTUAL':'PRONÓSTICO SOLICITADO'} · ${context.mission} · ${context.sector} · ${context.profile.name}`,'ag-ops-mode');add(head,'p',`Perú · ${time(context.times[0])} – ${time(context.times.at(-1))}`);add(head,'p',`Límites: ${context.profile.tmin} a ${context.profile.tmax} °C; HR ≤ ${context.profile.humidity}%; viento ≤ ${context.profile.wind} m/s.`);if(data.unavailable)add(head,'p','API no disponible. No se generaron resultados sintéticos de reemplazo.');const counts=add(head,'div','','ag-ops-counts');for(const source of SOURCES){const a=data.rows[source];const box=add(counts,'article','','ag-ops-count');add(box,'strong',source.toUpperCase());add(box,'h3',`${a.filter(r=>r.state==='compatible').length}/${a.length}`);add(box,'p',`Compatibles · ${a.filter(r=>r.state==='outside').length} fuera · ${a.filter(r=>r.state==='unknown').length} no evaluables`)}const paired=data.rows.ia.filter((r,i)=>r.state!=='unknown'&&data.rows.gfs[i].state!=='unknown');add(head,'p',`Muestras comparables: ${paired.length}/${context.times.length}. Clasificaciones distintas: ${paired.length?data.rows.ia.filter((r,i)=>r.state!=='unknown'&&data.rows.gfs[i].state!=='unknown'&&r.state!==data.rows.gfs[i].state).length:'—'}. No equivale a error del modelo.`)
    const timeline=add(result,'section','','panel ag-ops-panel');add(timeline,'h2','Comparación hora a hora');add(timeline,'p','Toca una hora para ver extremos, cobertura y motivo. Hora de Perú.');const legend=add(timeline,'div','','ag-ops-legend');for(const state of Object.keys(labels))add(legend,'span',labels[state],`ag-ops-${state}`);const detail=add(timeline,'div','Selecciona una hora.','ag-ops-detail');const grid=add(timeline,'div','','ag-ops-hours');for(let i=0;i<context.times.length;i++){const cell=add(grid,'div','','ag-ops-hour');add(cell,'small',new Intl.DateTimeFormat('es-PE',{timeZone:'America/Lima',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).format(new Date(context.times[i])));for(const source of SOURCES){const row=data.rows[source][i],b=add(cell,'button',`${source.toUpperCase()} ${row.state==='compatible'?'✓':row.state==='outside'?'×':'?'}`,`ag-ops-${row.state}`);b.type='button';b.setAttribute('aria-label',`${time(row.time)} ${source.toUpperCase()} ${labels[row.state]}`);b.onclick=()=>{detail.replaceChildren();add(detail,'strong',`${source.toUpperCase()} · ${time(row.time)} · ${labels[row.state]}`);for(const v of VARS){const f=row.fields[v],s=f?.stats;add(detail,'p',`${names[v]}: ${s?`${number(s.min)} / ${number(s.max)} ${units[v]} · cobertura válida ${number(s.valid_pct)}% · ${f.resolution} km${f.interpolated?' · interpolado':''}${f.stale?' · antiguo':''}${f.model?' · '+f.model:''}`:f?.error??'Sin datos'}`)}for(const reason of row.reasons)add(detail,'p',reason)}}}
    for(const source of SOURCES){const box=add(result,'section','','panel ag-ops-panel');add(box,'h2',`Intervalos · ${source.toUpperCase()}`);if(!data.intervals[source].length)add(box,'p','No hay muestras compatibles en este horizonte.');for(const r of data.intervals[source])add(box,'p',`${time(r.start)}${r.start===r.end?'':` – ${time(r.end)}`} · ${r.samples} muestra(s) consecutiva(s)`)}
  }
  run.onclick = async () => {
    const s = selectedSector(), p = selectedProfile(), m = selectedMission()
    if (!s || !p || !m) return
    clear()
    const token = serial
    controller = new AbortController()
    run.disabled = true
    cancel.disabled = false
    progress.hidden = false
    const times = horizon(mode.value)
    const context = {mode: mode.value, times, mission: m.title, sector: s.id, profile: {...p}}
    status.textContent = 'Consultando campos…'
    try {
      const data = await analyzeWindows({
        sector: s, profile: p, mode: context.mode, times, region: REGION, signal: controller.signal,
        onProgress(n, total) {
          if (token !== serial || disposed) return
          progress.max = total
          progress.value = n
          status.textContent = `Procesando campos · ${n}/${total}`
        }
      })
      if (token !== serial || disposed) return
      captureEvaluation({mission: m, sector: s, profile: p, mode: context.mode, times, data})
      render(data, context)
      const link = add(result, 'a', 'Ver informe de esta misión', 'button secondary')
      link.href = `#sar-informes/${encodeURIComponent(m.id)}`
      status.textContent = data.unavailable ? 'Servicio no disponible. Consulta detenida.' : 'Evaluación finalizada.'
    } catch (error) {
      if (token === serial && !disposed) status.textContent = error.message
    } finally {
      if (token === serial && !disposed) {
        controller = null
        run.disabled = false
        cancel.disabled = true
        progress.hidden = true
      }
    }
  }
  return ()=>{disposed=true;serial++;controller?.abort()}
}
