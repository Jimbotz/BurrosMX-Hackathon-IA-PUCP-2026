import {VARIABLES} from './weather-grid.mjs'
import {summarizeSector,complete,sharedCells,collectFields} from './sector-weather.mjs'
import {cardSummary} from './map-interaction.mjs'
const fmt=new Intl.DateTimeFormat('es-PE',{timeZone:'America/Lima',dateStyle:'short',timeStyle:'short'})
const num=v=>Number.isFinite(v)?v.toFixed(1):'—'
const sources=['ia','gfs'],variables=Object.keys(VARIABLES)
const label=s=>s==='ia'?'Modelo':'GFS'
const modeLabel=m=>({demo:'DEMO · DATOS SINTÉTICOS',historico:'HISTÓRICO · no actual',vivo:'PRONÓSTICO ACTUAL'})[m]
function el(tag,text,cls){const n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n}
function table(headers,rows){const wrap=el('div',null,'ag-quant-scroll'),t=el('table'),head=el('thead'),tr=el('tr');headers.forEach(h=>{const th=el('th',h);th.scope='col';tr.append(th)});head.append(tr);t.append(head);const body=el('tbody');rows.forEach(row=>{const r=el('tr');row.forEach((v,i)=>{const c=el(i===0?'th':'td',v);if(i===0)c.scope='row';r.append(c)});body.append(r)});t.append(body);wrap.append(t);const result=el('div',null,'ag-quant-result');const cards=el('div',null,'ag-quant-cards');for(const row of rows){const card=el('details',null,'ag-quant-card');const summary=el('summary');summary.append(el('strong',row[0]),el('span',cardSummary(headers,row)));card.append(summary);const body=el('dl');for(let i=1;i<headers.length;i++){body.append(el('dt',headers[i]),el('dd',row[i]))}card.append(body);cards.append(card)}result.append(wrap,cards);return result}
function plot(root,rows,unit){
  const all=rows.flatMap(r=>sources.map(s=>r[s])).filter(Number.isFinite)
  if(!all.length)return
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 620 230');svg.setAttribute('role','img');svg.setAttribute('aria-label',`Comparación temporal en ${unit}; los valores también están en la tabla.`)
  const add=(tag,attrs,text)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));if(text!=null)e.textContent=text;svg.append(e);return e}
  let low=Math.min(...all),high=Math.max(...all);if(high===low){low-=1;high+=1}const x=i=>65+i*530/Math.max(1,rows.length-1),y=v=>190-(v-low)/(high-low)*150
  for(let k=0;k<=4;k++){const v=low+(high-low)*k/4;add('line',{x1:65,x2:595,y1:y(v),y2:y(v),stroke:'#c9d5ce'});add('text',{x:57,y:y(v)+4,'text-anchor':'end',fill:'#48605a','font-size':12},num(v))}
  rows.forEach((r,i)=>add('text',{x:x(i),y:211,'text-anchor':'middle',fill:'#48605a','font-size':11},new Intl.DateTimeFormat('es-PE',{timeZone:'America/Lima',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).format(new Date(r.time))))
  sources.forEach((s,j)=>{const color=['#175343','#4279ad'][j];let prev=null;rows.forEach((r,i)=>{if(!Number.isFinite(r[s])){prev=null;return}if(prev)add('line',{x1:prev[0],y1:prev[1],x2:x(i),y2:y(r[s]),stroke:color,'stroke-width':2.5,'stroke-dasharray':j?'6 4':'none'});add('circle',{cx:x(i),cy:y(r[s]),r:4,fill:color});prev=[x(i),y(r[s])]})})
  root.append(svg,el('p',`Modelo: línea verde continua · GFS: línea azul discontinua · ${unit}. Los huecos indican datos insuficientes.`, 'ag-muted'))
}
function metadata(r){if(!r?.grid)return r?.error||'Sin respuesta';const m=r.grid.meta;return `${label(r.query.source)} · ${m.resolution_km} km${m.interpolated?' · interpolado':''}${m.stale?' · DATOS ANTIGUOS':''}${m.model_version?' · '+m.model_version:''}${m.notice?' · '+m.notice:''}`}
export function mountSectorAnalysis(container,{getMission,getQuery,getTimes,region,onSectorChange=()=>{}}){
  const root=container.querySelector('#ag-sector-weather')
  root.innerHTML=`<h2>Condiciones por sector</h2><p id="ag-q-context"></p><div class="ag-quant-actions"><button type="button" class="button primary" id="ag-q-snapshot">Analizar sectores en esta hora</button><button type="button" class="button secondary" id="ag-q-cancel" disabled>Cancelar consulta</button></div><label>Sector para evolución temporal<select id="ag-q-sector"></select></label><button type="button" class="button secondary" id="ag-q-series">Comparar evolución modelo / GFS</button><p id="ag-q-message" role="status" aria-live="polite"></p><div id="ag-q-output"></div><details class="ag-muted ag-limits"><summary>Cómo se calcula</summary><p>Usa la hora y los datos del panel de capas. El promedio se pondera por la superficie de cada celda dentro del sector; mínimos y máximos son de celdas modeladas, no ráfagas ni extremos medidos. La diferencia modelo − GFS no equivale a error. Los resultados no garantizan seguridad operativa.</p></details>`
  const $=id=>root.querySelector('#'+id),out=$('ag-q-output'),msg=$('ag-q-message'),select=$('ag-q-sector'),snap=$('ag-q-snapshot'),series=$('ag-q-series'),cancel=$('ag-q-cancel')
  let controller,serial=0,disposed=false
  const sectors=()=>getMission()?.search_plan?.sectors??[]
  function state(busy=false){const empty=!sectors().length;snap.disabled=busy||empty;series.disabled=busy||empty;select.disabled=busy||empty;cancel.disabled=!busy}
  function invalidate(){serial++;controller?.abort();controller=null;out.replaceChildren();const q=getQuery();$('ag-q-context').textContent=`${modeLabel(q.mode)} · ${fmt.format(new Date(q.time))} · evolución: ${VARIABLES[q.variable].label}`;msg.textContent=sectors().length?'Solicita un análisis para actualizar las estadísticas.':'Guarda un área con sectores desde el mapa operativo.';state()}
  function refresh(){const previous=select.value;select.replaceChildren();for(const s of sectors()){const option=el('option',s.id);option.value=s.id;select.append(option)}if(sectors().some(s=>s.id===previous))select.value=previous;invalidate();onSectorChange(select.value)}
  async function run(kind){
    invalidate();const token=serial,q=getQuery(),list=sectors(),sector=list.find(s=>s.id===select.value);if(!list.length||kind==='series'&&!sector)return
    controller=new AbortController();state(true);msg.textContent='Consultando campos meteorológicos…'
    const times=kind==='series'?getTimes():[q.time]
    const qs=times.flatMap(time=>(kind==='series'?[q.variable]:variables).flatMap(variable=>sources.map(source=>({mode:q.mode,time,variable,source}))))
    try{
      const fields=await collectFields(qs,region,controller.signal,undefined,(n,total)=>{if(token===serial&&!disposed)msg.textContent=`Campos procesados: ${n}/${total}`})
      if(disposed||token!==serial)return
      const find=(v,s,t)=>fields.find(r=>r.query.variable===v&&r.query.source===s&&r.query.time===t)
      const stats=(r,s)=>r?.grid?summarizeSector(s,r.grid,region):null
      out.append(el('h3',kind==='series'?`Evolución · ${sector.id}`:'Resumen de sectores'),el('p',`${modeLabel(q.mode)} · ${kind==='series'?'Serie de horas muestreadas':fmt.format(new Date(q.time))}`,q.mode==='demo'?'ag-quant-demo':'ag-muted'))
      if(kind==='snapshot'){
        // Lo que el modelo de 3 km cambia frente a GFS en cada sector, antes de las tablas.
        const ta=find('temperature_c','ia',q.time),tb=find('temperature_c','gfs',q.time)
        const diffs=q.mode!=='demo'&&ta?.grid&&tb?.grid&&!ta.grid.meta.stale&&!tb.grid.meta.stale?list.map(s=>{const x=stats(ta,s),y=stats(tb,s);return complete(x)&&complete(y)?[s.id,x.mean-y.mean]:null}).filter(Boolean):[]
        if(diffs?.length){const box=el('div',null,'ag-model-diff');box.append(el('span','Modelo BurrosMX · 3 km','model-seal'));const ul=el('ul');for(const [id,d] of diffs)ul.append(el('li',Math.abs(d)<0.5?`${id}: el modelo y GFS coinciden en temperatura.`:`${id}: el modelo ve ${num(Math.abs(d))} °C ${d<0?'menos':'más'} que GFS.`));box.append(ul);out.append(box)}
        for(const v of variables){const a=find(v,'ia',q.time),b=find(v,'gfs',q.time),unit=VARIABLES[v].unit
          out.append(el('h4',`${VARIABLES[v].label} (${unit})`),el('p',`${metadata(a)} | ${metadata(b)}`,'ag-muted'))
          const rows=list.map(s=>{const x=stats(a,s),y=stats(b,s);const show=z=>z?.mean==null?'—':`${num(z.min)} / ${num(z.mean)} / ${num(z.max)}`;const cov=z=>z?`${num(z.coverage_pct)}% / ${num(z.valid_pct)}% · ${z.cell_count}`:'—';return [s.id,show(x),cov(x),show(y),cov(y),complete(x)&&complete(y)&&!a.grid.meta.stale&&!b.grid.meta.stale?num(x.mean-y.mean):'—']})
          out.append(table(['Sector','Modelo mín / media / máx','Modelo cobertura total / válida · celdas','GFS mín / media / máx','GFS cobertura total / válida · celdas','Δ media modelo − GFS'],rows))
          const x=stats(a,sector||list[0]);if(x){const shared=list.filter(s=>s.id!==(sector||list[0]).id&&sharedCells(x,stats(a,s))>0).map(s=>s.id);out.append(el('p',`${(sector||list[0]).id} comparte celdas válidas del modelo con: ${shared.join(', ')||'ningún otro sector'}.`,'ag-muted'))}
        }
      }else{
        const rows=times.map(time=>{const row={time};for(const s of sources){const r=find(q.variable,s,time),z=stats(r,sector);row[s]=complete(z)&&!r.grid.meta.stale?z.mean:null;row[s+'detail']=z?`${num(z.valid_pct)}% · ${metadata(r)}`:metadata(r)}return row})
        plot(out,rows,VARIABLES[q.variable].unit);out.append(table(['Hora Perú','Modelo media','GFS media','Cobertura / fuente modelo','Cobertura / fuente GFS'],rows.map(r=>[fmt.format(new Date(r.time)),num(r.ia),num(r.gfs),r.iadetail,r.gfsdetail])))
      }
      const failures=fields.filter(r=>r.error);if(failures.length){out.append(el('p',`Campos fallidos: ${failures.length}. ${[...new Set(failures.map(r=>r.error))].join(' | ')}${fields.length<qs.length?' · consulta detenida: endpoint no disponible.':''}`,'ag-quant-demo'))}
      msg.textContent=fields.some(r=>r.grid)?'Análisis finalizado. Consulta las coberturas y metadatos.':'No se obtuvieron campos. No se sustituyeron por datos sintéticos.'
    }catch(e){if(!disposed&&token===serial)msg.textContent=e.message}finally{if(!disposed&&token===serial){controller=null;state()}}
  }
  const weather=container.querySelector('#ag-weather-panel'),changed=e=>{if(['ag-w-mode','ag-w-hour','ag-w-variable'].includes(e.target.id))invalidate()}
  weather.addEventListener('input',changed);weather.addEventListener('change',changed);select.addEventListener('change',()=>{invalidate();onSectorChange(select.value)});snap.addEventListener('click',()=>run('snapshot'));series.addEventListener('click',()=>run('series'));cancel.addEventListener('click',()=>{invalidate();msg.textContent='Consulta cancelada.'});refresh()
  return {refresh,selectSector(id){if(sectors().some(s=>s.id===id)&&select.value!==id){select.value=id;invalidate()}},dispose(){disposed=true;serial++;controller?.abort();weather.removeEventListener('input',changed);weather.removeEventListener('change',changed)}}
}
