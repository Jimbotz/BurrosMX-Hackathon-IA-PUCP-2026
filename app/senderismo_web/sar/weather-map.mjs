import {VARIABLES,validateGrid,gridCells,colorFor,demoGrid,requestGrid} from './weather-grid.mjs'
const fmt=new Intl.DateTimeFormat('es-PE',{timeZone:'America/Lima',dateStyle:'medium',timeStyle:'short'})
export function mountWeatherLayer(container,map,L,region){
  const root=container.querySelector('#ag-weather-panel')
  root.innerHTML=`<div class="ag-weather-head"><div><p class="eyebrow">ANDESSAR · INTELIGENCIA METEOROLÓGICA</p><h2>Capas IA / GFS</h2></div><span id="ag-weather-badge">Sin pronóstico</span></div>
  <p class="ag-muted">Compara la misma variable y hora con una escala de colores fija. La capa muestra celdas de una grilla, no mediciones exactas en el terreno.</p>
  <div class="ag-weather-fields"><label>Datos<select id="ag-w-mode"><option value="vivo">Pronóstico actual</option><option value="historico">Ejemplo histórico (15 julio 2024)</option><option value="demo">Demostración sintética</option></select></label><label>Fuente<select id="ag-w-source"><option value="ia">Modelo IA</option><option value="gfs">GFS</option></select></label><label>Variable<select id="ag-w-variable">${Object.entries(VARIABLES).map(([k,v])=>`<option value="${k}">${v.label}</option>`).join('')}</select></label></div>
  <label class="ag-weather-time">Hora de validez · Perú <output id="ag-w-time"></output><input id="ag-w-hour" type="range" min="0" max="23" value="0" step="1"></label>
  <div class="ag-weather-actions"><button type="button" id="ag-w-load" class="button primary">Mostrar capa</button><button type="button" id="ag-w-clear" class="button secondary">Ocultar capa</button><button type="button" id="ag-w-toggle" class="button secondary" disabled>Comparar con otra fuente</button><label>Opacidad <output id="ag-w-opacity-value">55%</output><input id="ag-w-opacity" type="range" min="15" max="90" value="55"></label></div>
  <div id="ag-w-legend" class="ag-weather-legend"></div><p id="ag-w-message" role="status" aria-live="polite">Selecciona una fuente y solicita el pronóstico.</p><p class="ag-muted">El modo demostración utiliza datos artificiales. No representa una predicción real ni permite tomar decisiones operativas.</p>`
  const $=id=>root.querySelector('#'+id),mode=$('ag-w-mode'),source=$('ag-w-source'),variable=$('ag-w-variable'),hour=$('ag-w-hour'),opacity=$('ag-w-opacity'),badge=$('ag-weather-badge'),message=$('ag-w-message'),legend=$('ag-w-legend'),toggle=$('ag-w-toggle')
  const pane=map.createPane('ag-weather-pane');pane.style.zIndex='350';pane.style.pointerEvents='none'
  const renderer=L.canvas({pane:'ag-weather-pane',padding:.1});const group=L.layerGroup().addTo(map)
  let base,controller,serial=0,disposed=false,active=null,enabled=false,timer
  function resetBase(){base=mode.value==='historico'?new Date('2024-07-15T05:00:00Z'):new Date();base.setUTCMinutes(0,0,0);hour.value='0'}
  const time=()=>new Date(+base+Number(hour.value)*3600000).toISOString()
  const query=()=>({mode:mode.value,source:source.value,variable:variable.value,time:time()})
  function showTime(){ $('ag-w-time').textContent=fmt.format(new Date(time())) }
  function clear(text='Capa oculta.'){clearTimeout(timer);serial++;controller?.abort();controller=null;group.clearLayers();active=null;badge.textContent='Sin pronóstico';badge.classList.remove('ag-demo');legend.replaceChildren();message.textContent=text;toggle.disabled=true; $('ag-w-load').disabled=false}
  function changed(){showTime();clear(enabled?'Actualizando capa…':'Pulsa Mostrar capa para comenzar.');if(enabled)timer=setTimeout(load,250)}
  resetBase();showTime()
  mode.addEventListener('change',()=>{resetBase();if(mode.value==='demo')enabled=true;changed()});source.addEventListener('change',changed);variable.addEventListener('change',changed);hour.addEventListener('input',changed)
  function draw(data,q){
    group.clearLayers();const cells=gridCells(data,region),v=VARIABLES[q.variable];if(!cells.length)throw Error('No hay celdas con datos dentro de la región.')
    for(const cell of cells)L.rectangle(cell.bounds,{renderer,pane:'ag-weather-pane',stroke:false,fillColor:colorFor(cell.value,q.variable),fillOpacity:Number(opacity.value)/100,interactive:false}).addTo(group)
    legend.replaceChildren();const title=document.createElement('strong');title.textContent=`${v.label} (${v.unit}) · escala fija`;legend.append(title)
    const bar=document.createElement('div');bar.className='ag-weather-colors';for(const c of v.colors){const sw=document.createElement('span');sw.style.backgroundColor=c;bar.append(sw)}legend.append(bar)
    const limits=document.createElement('p');limits.textContent=`≤ ${v.min} ${v.unit} — ≥ ${v.max} ${v.unit}`;legend.append(limits)
    const values=cells.map(c=>c.value);const m=data.meta;badge.textContent=q.mode==='demo'?'DEMO · DATOS SINTÉTICOS':`${q.source.toUpperCase()} · ${m.resolution_km} km${m.interpolated?' · interpolado':''}`;badge.classList.toggle('ag-demo',q.mode==='demo')
    message.textContent=`${q.mode==='demo'?'Datos artificiales, no usar operativamente. ':q.mode==='historico'?'Ejemplo histórico, no actual. ':''}${q.source==='ia'?'IA':'GFS'} · ${fmt.format(new Date(q.time))} · ${cells.length} celdas visibles en la región · rango ${Math.min(...values).toFixed(1)} a ${Math.max(...values).toFixed(1)} ${v.unit}${m.interpolated?' · grilla interpolada':''}${m.stale?' · DATOS ANTIGUOS':''}${m.notice?' · '+String(m.notice):''}${q.source==='ia'?' · modelo: '+m.model_version:''}`
    active=q;toggle.disabled=false;toggle.textContent=q.source==='ia'?'Comparar con GFS':'Comparar con IA'
  }
  async function load(){
    if(disposed)return;enabled=true;clear('Consultando campo meteorológico…');const token=serial,q=query();controller=new AbortController();$('ag-w-load').disabled=true
    try{const data=q.mode==='demo'?validateGrid(demoGrid(q,region),q):await requestGrid(q,controller.signal);if(disposed||token!==serial)return;draw(data,q)}catch(e){if(!disposed&&token===serial){clear(e.message+' Puedes probar el modo demostración por separado.')}}finally{if(!disposed&&token===serial)$('ag-w-load').disabled=false}
  }
  $('ag-w-load').addEventListener('click',load);$('ag-w-clear').addEventListener('click',()=>{enabled=false;clear()});toggle.addEventListener('click',()=>{if(active){source.value=active.source==='ia'?'gfs':'ia';load()}})
  opacity.addEventListener('input',()=>{$('ag-w-opacity-value').textContent=`${opacity.value}%`;group.eachLayer(layer=>layer.setStyle({fillOpacity:Number(opacity.value)/100}))})
  const dispose=()=>{disposed=true;enabled=false;clear();group.remove();renderer.remove()}
  dispose.getQuery=query
  dispose.getTimes=()=>[0,4,8,12,16,20,23].map(h=>new Date(+base+h*3600000).toISOString())
  return dispose
}
