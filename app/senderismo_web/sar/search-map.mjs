import {createMissionStore} from './mission-store.mjs'
import {REGION,inRegion,buildSearchPlan} from './search-geometry.mjs'

export function mountSearchMap(container, missionId) {
  container.innerHTML=`<section class="ag-map-page">
    <a class="button secondary" href="#sar">← Centro de operaciones</a>
    <p class="eyebrow">ANDESSAR · CARTOGRAFÍA OPERATIVA</p><h1 id="page-title" tabindex="-1">Mapa de búsqueda</h1>
    <p class="ag-muted">Ejercicio local. Selecciona una misión ficticia, marca la última posición y dibuja un área convexa. Los sectores son divisiones geométricas, no probabilidades de localización.</p>
    <div class="ag-map-layout"><div class="panel ag-map-panel"><div id="ag-search-map" aria-label="Mapa satelital regional"></div></div>
    <aside class="panel ag-map-controls">
      <label>Misión<select id="ag-map-mission"></select></label>
      <p id="ag-map-position" class="ag-muted"></p>
      <button type="button" class="button secondary" id="ag-mark-position">Marcar última ubicación</button>
      <button type="button" class="button secondary" id="ag-draw-area">Dibujar área de búsqueda</button>
      <button type="button" class="button secondary" id="ag-undo-vertex">Deshacer vértice</button>
      <button type="button" class="button secondary" id="ag-finish-area">Finalizar polígono</button>
      <button type="button" class="button secondary" id="ag-clear-area">Quitar área</button>
      <label>Divisiones por eje<select id="ag-grid-size"><option value="2">2 × 2</option><option value="3" selected>3 × 3</option><option value="4">4 × 4</option><option value="5">5 × 5</option></select></label>
      <button type="button" class="button primary" id="ag-save-plan">Guardar cambios</button>
      <button type="button" class="button secondary" id="ag-export-plan">Exportar sectores GeoJSON</button>
      <p role="status" id="ag-map-message" aria-live="polite"></p>
      <p class="ag-muted">Solo cartografía regional. Guarda antes de salir: los cambios no guardados se descartan. El análisis meteorológico aún no está conectado.</p>
    </aside></div>
    <section class="panel ag-sector-panel"><h2>Sectores de búsqueda</h2><p id="ag-area-summary"></p><div id="ag-sector-list"></div></section>
  </section>`
  const $=id=>container.querySelector('#'+id), msg=t=>{$('ag-map-message').textContent=t}
  const select=$('ag-map-mission'), grid=$('ag-grid-size'), L=globalThis.L
  let store, map, layers, mission, point=null, vertices=[], plan=null, mode='idle', dirty=false, outside=false
  const buttons=['ag-mark-position','ag-draw-area','ag-undo-vertex','ag-finish-area','ag-clear-area','ag-save-plan','ag-export-plan']
  const disable=()=>{for(const id of buttons) $(id).disabled=true;grid.disabled=true;select.disabled=true}
  const [west,south,east,north]=REGION
  try {
    store=createMissionStore();const missions=store.list()
    for(const m of missions){const o=document.createElement('option');o.value=m.id;o.textContent=m.title;select.append(o)}
    if(!missions.length){disable();msg('Crea una misión desde el centro de operaciones antes de abrir el mapa.')}
    if(!L) throw Error('Leaflet no está disponible.')
    const bounds=L.latLngBounds([south,west],[north,east])
    map=L.map($('ag-search-map'),{maxBounds:bounds,maxBoundsViscosity:1,minZoom:7,maxZoom:13,attributionControl:true}).fitBounds(bounds)
    L.tileLayer('teselas/satelite/{z}/{x}/{y}.webp',{bounds,minZoom:7,maxZoom:13,noWrap:true,attribution:'Copernicus Sentinel-2 · <a href="creditos.html">Fuentes y créditos</a>'}).addTo(map)
    layers=L.layerGroup().addTo(map)
    L.control.scale({imperial:false}).addTo(map)
    if(missions.length){if(missions.some(m=>m.id===missionId))select.value=missionId;load()}
  }catch(e){disable();msg(e.message);return ()=>map?.remove()}
  function render(){
    layers.clearLayers()
    if(point && !outside)L.circleMarker([point[1],point[0]],{radius:8,color:'#fff',weight:3,fillColor:'#ce4736',fillOpacity:1}).bindTooltip('Última ubicación conocida').addTo(layers)
    if(plan){
      L.geoJSON(plan.geometry,{style:{color:'#f6e7ba',weight:3,fill:false}}).addTo(layers)
      for(const s of plan.sectors){L.geoJSON(s.geometry,{style:{color:'#e5f2ef',weight:1.5,fillColor:'#21a79b',fillOpacity:.25}}).bindTooltip(`${s.id} · ${s.area_km2.toFixed(3)} km²`,{permanent:true,direction:'center',className:'ag-sector-label'}).addTo(layers)}
    }else if(vertices.length){L.polyline(vertices.map(([x,y])=>[y,x]),{color:'#ffdc8a',weight:3,dashArray:'5 4'}).addTo(layers);for(const [x,y] of vertices)L.circleMarker([y,x],{radius:4,color:'#ffdc8a',fillOpacity:1}).addTo(layers)}
    $('ag-map-position').textContent=point?`Última ubicación: ${point[1].toFixed(5)}, ${point[0].toFixed(5)}${outside?' · fuera de cobertura':''}`:'Última ubicación no registrada.'
    $('ag-area-summary').textContent=plan?`${plan.sectors.length} sectores · ${plan.area_km2.toFixed(3)} km² aproximados`:'Sin área delimitada.'
    const list=$('ag-sector-list');list.replaceChildren()
    for(const s of plan?.sectors??[]){const item=document.createElement('span');item.textContent=`${s.id} · ${s.area_km2.toFixed(3)} km²`;list.append(item)}
    $('ag-undo-vertex').disabled=mode!=='draw'||!vertices.length
    $('ag-finish-area').disabled=mode!=='draw'||vertices.length<3
    $('ag-save-plan').disabled=!mission||mode==='draw'||outside||!dirty
    $('ag-export-plan').disabled=!plan||dirty
  }
  function load(){
    mission=store.list().find(m=>m.id===select.value);if(!mission)return
    point=mission.latitude==null||mission.longitude==null?null:[mission.longitude,mission.latitude];outside=!!point&&!inRegion(point)
    plan=mission.search_plan??null;vertices=[];mode='idle';dirty=false;grid.value=String(plan?.grid??3)
    render()
    if(plan)map.fitBounds(L.geoJSON(plan.geometry).getBounds(),{padding:[25,25],maxZoom:13})
    else if(point&&!outside)map.setView([point[1],point[0]],12)
    else map.fitBounds([[south,west],[north,east]])
    msg(outside?'La posición existente está fuera de la región. Corrígela en el mapa para guardar.':'Selecciona una herramienta para comenzar.')
  }
  const act=(id,fn)=>$(id).addEventListener('click',()=>{try{fn()}catch(e){msg(e.message)}})
  select.addEventListener('change',()=>{try{if(dirty&&!confirm('¿Descartar los cambios no guardados?')){select.value=mission.id;return}load()}catch(e){msg(e.message)}})
  act('ag-mark-position',()=>{if(mode==='draw')throw Error('Finaliza o quita el polígono primero.');mode='point';msg('Haz clic sobre el mapa para marcar la última ubicación.')})
  act('ag-draw-area',()=>{if(plan&&!confirm('¿Reemplazar el área actual?'))return;plan=null;vertices=[];mode='draw';dirty=true;render();msg('Marca los vértices en orden alrededor de un polígono convexo y pulsa Finalizar.')})
  act('ag-undo-vertex',()=>{vertices.pop();render()})
  act('ag-finish-area',()=>{plan=buildSearchPlan(vertices,Number(grid.value));mode='idle';vertices=[];dirty=true;render();msg('Área delimitada. Guarda los cambios para conservarla.')})
  act('ag-clear-area',()=>{if(!confirm('¿Quitar el área y todos sus sectores?'))return;plan=null;vertices=[];mode='idle';dirty=true;render();msg('Área retirada. Guarda para aplicar el cambio.')})
  grid.addEventListener('change',()=>{try{if(plan){plan=buildSearchPlan(plan.geometry.coordinates[0],Number(grid.value));dirty=true;render()}}catch(e){msg(e.message)}})
  map.on('click',e=>{if(!mission||mode==='idle')return;const p=[e.latlng.lng,e.latlng.lat];if(!inRegion(p)){msg('Punto fuera de cobertura.');return}if(mode==='point'){point=p;outside=false;dirty=true;mode='idle';msg('Posición marcada. Guarda para conservarla.')}else{if(vertices.length>=64){msg('Máximo 64 vértices.');return}vertices.push(p);msg(`${vertices.length} vértices marcados.`)}render()})
  act('ag-save-plan',()=>{mission=store.saveSearchPlan(mission.id,{latitude:point?.[1]??null,longitude:point?.[0]??null,vertices:plan?.geometry.coordinates[0]??null,grid:Number(grid.value)});plan=mission.search_plan;dirty=false;render();msg('Cambios guardados localmente.')})
  act('ag-export-plan',()=>{const data={type:'FeatureCollection',features:plan.sectors.map(s=>({type:'Feature',geometry:s.geometry,properties:{id:s.id,mission_id:mission.id,area_km2:s.area_km2}}))};const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/geo+json'}));const a=document.createElement('a');a.href=url;a.download='sectores-sar.geojson';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)})
  return ()=>map?.remove()
}
