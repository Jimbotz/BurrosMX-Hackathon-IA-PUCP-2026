import {createMissionStore} from './mission-store.mjs'
import {REGION,inRegion,buildSearchPlan,sectorGeoJSON} from './search-geometry.mjs'
import {mountWeatherLayer} from './weather-map.mjs'
import {mountSectorAnalysis} from './sector-weather-ui.mjs'
import {resolveMission,rememberMission} from './navigation.mjs'
import {resolveSector,sectorStyle,mapControls} from './map-interaction.mjs'
import {canShareSarFile, exportMessages, exportSarFile} from './export-file.mjs'
const areaLabel=a=>a<.001?`${Math.round(a*1e6)} m²`:`${a.toFixed(3)} km²`

export function mountSearchMap(container, missionId, {weatherOnly = false} = {}) {
  container.innerHTML=`<section class="ag-map-page ${weatherOnly ? 'ag-weather-view' : 'ag-search-view'}">
    <a class="button secondary" href="#sar">← Centro de operaciones</a>
    <p class="eyebrow">ANDESSAR · ${weatherOnly ? 'INTELIGENCIA METEOROLÓGICA' : 'CARTOGRAFÍA OPERATIVA'}</p><h1 id="page-title" tabindex="-1">${weatherOnly ? 'Análisis meteorológico' : 'Mapa de búsqueda'}</h1>
    <p class="ag-muted">${weatherOnly ? 'Consulta el pronóstico sobre los sectores guardados. La geometría se edita desde el mapa operativo.' : 'Ejercicio local. Selecciona una misión ficticia, marca la última posición y dibuja un área convexa. Los sectores son divisiones geométricas, no probabilidades de localización.'}</p>
    <section id="ag-weather-panel" class="panel ag-weather-panel" aria-label="Capas meteorológicas" ${weatherOnly ? '' : 'hidden'}></section>
    <div class="ag-map-layout">
    <section class="panel ag-map-controls ag-map-mission-panel">
      <label>Misión<select id="ag-map-mission"></select></label>
      <p id="ag-map-position" class="ag-muted"></p>
      </section>
    <section class="panel ag-map-controls ag-map-tools">
      <div class="ag-map-view-actions"><button type="button" class="button secondary" id="ag-map-center">Centrar búsqueda</button><button type="button" class="button secondary" id="ag-map-expand" aria-pressed="false">Ampliar mapa</button></div>
      <div class="ag-map-edit ag-map-tool-grid" ${weatherOnly ? 'hidden' : ''}>
      <button type="button" class="button secondary" id="ag-mark-position">Marcar última ubicación</button>
      <button type="button" class="button secondary" id="ag-draw-area">Dibujar área de búsqueda</button>
      <button type="button" class="button secondary" id="ag-undo-vertex">Deshacer vértice</button>
      <button type="button" class="button secondary" id="ag-finish-area">Finalizar polígono</button>
      </div>
      <p role="status" id="ag-map-message" aria-live="polite"></p>
      <p id="ag-map-selection" class="ag-muted" aria-live="polite"></p>
    </section>
    <div class="panel ag-map-panel"><div id="ag-search-map" aria-label="Mapa satelital regional"></div></div>
    <section class="panel ag-map-controls ag-map-actions">
      <div class="ag-map-edit" ${weatherOnly ? 'hidden' : ''}>
      <button type="button" class="button secondary" id="ag-clear-area">Quitar área</button>
      <label>Divisiones por eje<select id="ag-grid-size"><option value="2">2 × 2</option><option value="3" selected>3 × 3</option><option value="4">4 × 4</option><option value="5">5 × 5</option></select></label>
      <button type="button" class="button primary" id="ag-save-plan">Guardar cambios</button>
      <button type="button" class="button secondary" id="ag-export-plan">Exportar sectores GeoJSON</button>
      <button type="button" class="button secondary" id="ag-share-plan" hidden>Compartir sectores GeoJSON</button>
      </div>
      <button type="button" id="ag-switch-map" class="button secondary">${weatherOnly ? 'Editar área en mapa operativo' : 'Consultar meteorología →'}</button>
      <p class="ag-muted">${weatherOnly ? 'Vista de consulta. Solo se muestran geometrías guardadas.' : 'Guarda antes de salir: los cambios no guardados se descartan.'} El zoom superior a 13 amplía digitalmente la imagen, sin añadir detalle satelital.</p>
    </section></div>
    <section class="panel ag-sector-panel"><h2>Sectores de búsqueda</h2><p id="ag-area-summary"></p><div id="ag-sector-list"></div></section>
    <section id="ag-sector-weather" class="panel ag-sector-weather" ${weatherOnly ? '' : 'hidden'}></section>
  </section>`
  const $=id=>container.querySelector('#'+id), msg=t=>{$('ag-map-message').textContent=t}
  const select=$('ag-map-mission'), grid=$('ag-grid-size'), L=globalThis.L
  const geoFile = ['sectores-sar.geojson', 'application/geo+json']
  const exportButton = $('ag-export-plan'), shareButton = $('ag-share-plan'), message = $('ag-map-message')
  shareButton.hidden = !canShareSarFile(...geoFile)
  let exporting = false
  let analysis, selectedSector=null, expanded=false, frame=0
  const sectorLayers=new Map(), sectorButtons=new Map()
  let store, map, layers, mission, point=null, vertices=[], plan=null, mode='idle', dirty=false, outside=false
  const buttons=['ag-mark-position','ag-draw-area','ag-undo-vertex','ag-finish-area','ag-clear-area','ag-save-plan','ag-export-plan','ag-share-plan']
  const disable=()=>{for(const id of buttons) $(id).disabled=true;grid.disabled=true;select.disabled=true}
  const disableView=()=>{disable();for(const id of ['ag-map-center','ag-map-expand','ag-switch-map']) $(id).disabled=true}
  const [west,south,east,north]=REGION
  try {
    store=createMissionStore();const missions=store.list()
    for(const m of missions){const o=document.createElement('option');o.value=m.id;o.textContent=m.title;select.append(o)}
    if(!missions.length){disable();msg('No hay misiones. Crea una desde la pestaña Misiones.');$('ag-switch-map').disabled=true}
    if(!L) throw Error('Leaflet no está disponible.')
    const bounds=L.latLngBounds([south,west],[north,east])
    map=L.map($('ag-search-map'),{maxBounds:bounds,maxBoundsViscosity:1,minZoom:7,maxZoom:16,attributionControl:true}).fitBounds(bounds)
    L.tileLayer('teselas/satelite/{z}/{x}/{y}.webp',{bounds,minZoom:7,maxNativeZoom:13,maxZoom:16,noWrap:true,attribution:'Copernicus Sentinel-2 · <a href="creditos.html">Fuentes y créditos</a>'}).addTo(map)
    layers=L.layerGroup().addTo(map)
    L.control.scale({imperial:false}).addTo(map)
    if(missions.length){select.value=resolveMission(missions,missionId);load()}
  }catch(e){disableView();msg(e.message);return ()=>map?.remove()}
  function render(){
    layers.clearLayers();sectorLayers.clear();sectorButtons.clear()
    selectedSector=resolveSector(plan?.sectors,selectedSector)
    if(plan){
      L.geoJSON(plan.geometry,{style:{color:'#f6e7ba',weight:3,fill:false}}).addTo(layers)
      for(const s of plan.sectors){const layer=L.geoJSON(s.geometry,{style:sectorStyle(false,weatherOnly)}).bindTooltip(`${s.id} · ${areaLabel(s.area_km2)}`,{permanent:false,sticky:true,className:'ag-sector-label'}).addTo(layers);layer.on('click',()=>{if(mode==='idle') chooseSector(s.id)});sectorLayers.set(s.id,layer)}
    }else if(vertices.length){L.polyline(vertices.map(([x,y])=>[y,x]),{color:'#ffdc8a',weight:3,dashArray:'5 4'}).addTo(layers);for(const [x,y] of vertices)L.circleMarker([y,x],{radius:4,color:'#ffdc8a',fillOpacity:1}).addTo(layers)}
    if(point && !outside)L.circleMarker([point[1],point[0]],{radius:8,color:'#fff',weight:3,fillColor:'#ce4736',fillOpacity:1}).bindTooltip('Última ubicación conocida').addTo(layers)
    $('ag-map-position').textContent=point?`Última ubicación: ${point[1].toFixed(5)}, ${point[0].toFixed(5)}${outside?' · fuera de cobertura':''}`:'Última ubicación no registrada.'
    $('ag-area-summary').textContent=plan?`${plan.sectors.length} sectores · ${plan.area_km2.toFixed(3)} km² aproximados`:'Sin área delimitada.'
    const list=$('ag-sector-list');list.replaceChildren()
    for(const s of plan?.sectors??[]){const item=document.createElement('button');item.type='button';item.className='button secondary';item.textContent=`${s.id} · ${areaLabel(s.area_km2)}`;item.addEventListener('click',()=>{if(mode==='idle')chooseSector(s.id,true)});sectorButtons.set(s.id,item);list.append(item)}
    const controls=mapControls({hasMission:!!mission,mode,vertexCount:vertices.length,hasPlan:!!plan,dirty,outside,weatherOnly})
    const controlIds={mark:'ag-mark-position',draw:'ag-draw-area',undo:'ag-undo-vertex',finish:'ag-finish-area',clear:'ag-clear-area',save:'ag-save-plan'}
    for(const [key,id] of Object.entries(controlIds)) $(id).disabled=!controls[key]
    exportButton.disabled = shareButton.disabled = exporting || !controls.export
    grid.disabled=!controls.grid
    $('ag-mark-position').setAttribute('aria-pressed',String(mode==='point'))
    $('ag-draw-area').setAttribute('aria-pressed',String(mode==='draw'))
    updateSelection()
  }
  function updateSelection(){
    for(const [id,layer] of sectorLayers)layer.setStyle(sectorStyle(id===selectedSector,weatherOnly))
    for(const [id,button] of sectorButtons){button.setAttribute('aria-pressed',String(id===selectedSector));button.disabled=mode!=='idle'}
    const chosen=plan?.sectors.find(s=>s.id===selectedSector)
    $('ag-map-selection').textContent=chosen?`Sector seleccionado: ${chosen.id} · ${areaLabel(chosen.area_km2)}`:'Toca un sector o selecciónalo en la lista.'
  }
  function chooseSector(id,zoom=false,fromAnalysis=false){
    if(mode!=='idle'||!plan?.sectors.some(s=>s.id===id))return
    selectedSector=id;updateSelection()
    if(zoom)map.fitBounds(sectorLayers.get(id).getBounds(),{padding:[25,25],maxZoom:16})
    if(!fromAnalysis)analysis?.selectSector(id)
  }
  function centerSearch(){
    if(plan)map.fitBounds(L.geoJSON(plan.geometry).getBounds(),{padding:[25,25],maxZoom:16})
    else if(vertices.length)map.fitBounds(L.latLngBounds(vertices.map(([x,y])=>[y,x])),{padding:[25,25],maxZoom:16})
    else if(point&&!outside)map.setView([point[1],point[0]],12)
    else map.fitBounds([[south,west],[north,east]])
  }
  function load(){
    mission=store.list().find(m=>m.id===select.value);if(!mission)return
    rememberMission(mission.id)
    point=mission.latitude==null||mission.longitude==null?null:[mission.longitude,mission.latitude];outside=!!point&&!inRegion(point)
    plan=mission.search_plan??null;vertices=[];mode='idle';dirty=false;selectedSector=null;grid.value=String(plan?.grid??3)
    render()
    analysis?.refresh()
    centerSearch()
    msg(outside?'La posición existente está fuera de la región. Corrígela en el mapa operativo.':weatherOnly?'Consulta de geometría guardada.':'Selecciona una herramienta para comenzar.')
  }
  const act=(id,fn)=>$(id).addEventListener('click',()=>{try{fn()}catch(e){msg(e.message)}})
  select.addEventListener('change',()=>{try{if(dirty&&!confirm('¿Descartar los cambios no guardados?')){select.value=mission.id;return}load()}catch(e){msg(e.message)}})
  act('ag-switch-map',()=>{if(!mission)return;if(dirty){msg('Guarda los cambios antes de cambiar de herramienta.');return}location.hash=`${weatherOnly?'sar-mapa':'sar-meteo'}/${encodeURIComponent(mission.id)}`})
  act('ag-map-center',centerSearch)
  act('ag-map-expand',()=>{expanded=!expanded;const panel=$('ag-search-map');panel.classList.toggle('ag-map-expanded',expanded);$('ag-map-expand').setAttribute('aria-pressed',String(expanded));$('ag-map-expand').textContent=expanded?'Reducir mapa':'Ampliar mapa';if(frame)cancelAnimationFrame(frame);frame=requestAnimationFrame(()=>{frame=0;map.invalidateSize({pan:false})})})
  act('ag-mark-position',()=>{if(mode==='draw')throw Error('Finaliza o quita el polígono primero.');mode='point';render();msg('Haz clic sobre el mapa para marcar la última ubicación.')})
  act('ag-draw-area',()=>{if(plan&&!confirm('¿Reemplazar el área actual?'))return;plan=null;selectedSector=null;vertices=[];mode='draw';dirty=true;render();msg('Marca los vértices en orden alrededor de un polígono convexo y pulsa Finalizar.')})
  act('ag-undo-vertex',()=>{vertices.pop();render()})
  act('ag-finish-area',()=>{plan=buildSearchPlan(vertices,Number(grid.value));mode='idle';vertices=[];dirty=true;render();msg('Área delimitada. Guarda los cambios para conservarla.')})
  act('ag-clear-area',()=>{if(!confirm('¿Quitar el área y todos sus sectores?'))return;plan=null;vertices=[];mode='idle';dirty=true;render();msg('Área retirada. Guarda para aplicar el cambio.')})
  grid.addEventListener('change',()=>{try{if(plan){plan=buildSearchPlan(plan.geometry.coordinates[0],Number(grid.value));dirty=true;render()}}catch(e){msg(e.message)}})
  map.on('click',e=>{if(weatherOnly||!mission||mode==='idle')return;const p=[e.latlng.lng,e.latlng.lat];if(!inRegion(p)){msg('Punto fuera de cobertura.');return}if(mode==='point'){point=p;outside=false;dirty=true;mode='idle';msg('Posición marcada. Guarda para conservarla.')}else{if(vertices.length>=64){msg('Máximo 64 vértices.');return}vertices.push(p);msg(`${vertices.length} vértices marcados.`)}render()})
  act('ag-save-plan',()=>{mission=store.saveSearchPlan(mission.id,{latitude:point?.[1]??null,longitude:point?.[0]??null,vertices:plan?.geometry.coordinates[0]??null,grid:Number(grid.value)});plan=mission.search_plan;dirty=false;render();msg('Cambios guardados localmente.')})
  async function exportPlan(action) {
    if (exportButton.disabled) return
    exporting = exportButton.disabled = shareButton.disabled = true
    try {
      const result = await exportSarFile(...geoFile, sectorGeoJSON(mission.id, plan.sectors), action)
      message.textContent = exportMessages[result] ?? ''
    } catch (error) {
      message.textContent = error.message
    } finally {
      exporting = false
      const enabled = mapControls({hasMission: !!mission, mode, hasPlan: !!plan, dirty, weatherOnly}).export
      exportButton.disabled = shareButton.disabled = !enabled
    }
  }
  exportButton.onclick = () => exportPlan('save')
  shareButton.onclick = () => exportPlan('share')
  let disposeWeather
  try{if(weatherOnly)disposeWeather=mountWeatherLayer(container,map,L,REGION)}catch(e){$('ag-weather-panel').textContent='No se pudo iniciar la capa meteorológica: '+e.message}
  if(weatherOnly && disposeWeather){
    try{analysis=mountSectorAnalysis(container,{getMission:()=>mission,getQuery:disposeWeather.getQuery,getTimes:disposeWeather.getTimes,region:REGION,onSectorChange:id=>chooseSector(id,false,true)})}catch(e){$('ag-sector-weather').textContent='No se pudo iniciar el análisis: '+e.message}
  }
  const dispose=()=>{if(frame)cancelAnimationFrame(frame);analysis?.dispose();disposeWeather?.();map?.remove()}
  dispose.hasUnsavedChanges=()=>!weatherOnly && dirty
  return dispose
}
