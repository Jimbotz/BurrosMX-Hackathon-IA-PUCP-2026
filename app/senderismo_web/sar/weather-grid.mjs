// Contrato de campos meteorológicos; independiente de Leaflet y del backend.
import {apiUrl,offlineMessage} from '../api.mjs'
export const VARIABLES = {
  temperature_c: {label:'Temperatura',unit:'°C',min:-15,max:25,colors:['#2548a5','#69a7e4','#f2e9a5','#e78442','#b52637']},
  humidity_pct: {label:'Humedad relativa',unit:'%',min:0,max:100,colors:['#b16b35','#eed4a5','#d5ebdf','#67b7ad','#075d83']},
  wind_speed_mps: {label:'Velocidad del viento',unit:'m/s',min:0,max:20,colors:['#e7f5e6','#91cbb5','#f0cf69','#e97e3c','#af2841']}
}
const sameTime=(a,b)=>typeof a==='string'&&typeof b==='string'&&Number.isFinite(Date.parse(a))&&Date.parse(a)===Date.parse(b)
function axis(a,limit){
  if(!Array.isArray(a)||a.length<2||a.length>250||a.some(v=>!Number.isFinite(v)||Math.abs(v)>limit))throw Error('Eje geográfico inválido.')
  const sign=Math.sign(a[1]-a[0]);if(!sign||a.slice(1).some((v,i)=>Math.sign(v-a[i])!==sign))throw Error('Eje geográfico no monótono.')
  return a
}
export function validateGrid(data,query){
  const m=data?.meta
  if(!m||m.source!==query.source||m.mode!==query.mode||m.variable!==query.variable||!sameTime(m.time,query.time))throw Error('La respuesta no coincide con la fuente, modo, variable u hora solicitada.')
  if(!Number.isFinite(m.resolution_km)||m.resolution_km<=0||typeof m.interpolated!=='boolean'||typeof m.stale!=='boolean')throw Error('Faltan metadatos de resolución, interpolación o vigencia.')
  if(query.source==='ia'&&!m.model_version)throw Error('Falta identificar el modelo de IA.')
  const lat=axis(data.latitudes,90),lon=axis(data.longitudes,180)
  if(lat.length*lon.length>10000||!Array.isArray(data.values)||data.values.length!==lat.length||data.values.some(r=>!Array.isArray(r)||r.length!==lon.length||r.some(v=>v!==null&&!Number.isFinite(v))))throw Error('Dimensiones o valores de la grilla inválidos.')
  return data
}
export function cellEdges(a){
  const edges=[a[0]-(a[1]-a[0])/2]
  for(let i=1;i<a.length;i++)edges.push((a[i-1]+a[i])/2)
  edges.push(a.at(-1)+(a.at(-1)-a.at(-2))/2);return edges
}
export function gridCells(data,region){
  const ys=cellEdges(data.latitudes),xs=cellEdges(data.longitudes),[w,s,e,n]=region,out=[]
  for(let i=0;i<data.latitudes.length;i++)for(let j=0;j<data.longitudes.length;j++){
    const value=data.values[i][j];if(value===null)continue
    const south=Math.max(s,Math.min(ys[i],ys[i+1])),north=Math.min(n,Math.max(ys[i],ys[i+1])),west=Math.max(w,Math.min(xs[j],xs[j+1])),east=Math.min(e,Math.max(xs[j],xs[j+1]));if(south>=north||west>=east)continue
    out.push({bounds:[[south,west],[north,east]],value})
  }return out
}
export function colorFor(value,variable){const v=VARIABLES[variable];if(!v||!Number.isFinite(value))return null;return v.colors[Math.min(v.colors.length-1,Math.max(0,Math.floor((value-v.min)/(v.max-v.min)*v.colors.length)))]}
export function demoGrid(query,region){
  // Valores y mallas sintéticos: NO son resultados del ensamble ni GFS real.
  const [w,s,e,n]=region, rows=query.source==='ia'?70:17,cols=query.source==='ia'?35:13
  const latitudes=Array.from({length:rows},(_,i)=>s+(n-s)*(i+.5)/rows),longitudes=Array.from({length:cols},(_,j)=>w+(e-w)*(j+.5)/cols)
  const hour=new Date(query.time).getUTCHours(),phase=2*Math.PI*hour/24
  const values=latitudes.map((_,i)=>longitudes.map((_,j)=>{const x=(j+.5)/cols,y=(i+.5)/rows,z=Math.sin(8*x+5*y)+Math.cos(7*y-3*x),detail=query.source==='ia'?1.5*Math.sin(33*x+19*y):0;return Math.round(10*({temperature_c:8+6*Math.sin(phase)+4*z+detail,humidity_pct:Math.max(0,Math.min(100,65-12*z+8*Math.cos(phase)+detail)),wind_speed_mps:Math.max(0,7+3*z+2*Math.sin(phase)+detail)}[query.variable]))/10}))
  return {meta:{...query,resolution_km:query.source==='ia'?3:27,interpolated:false,stale:false,model_version:'DEMO SINTÉTICA'},latitudes,longitudes,values}
}
export async function requestGrid(query,signal,fetcher=globalThis.fetch){
  const params=new URLSearchParams(query)
  let response
  try{response=await fetcher(apiUrl(`/api/meteo/grid?${params}`),{signal,cache:'no-store'})}catch(e){if(signal?.aborted||!(e instanceof TypeError))throw e;throw Error(offlineMessage())}  // TypeError = fallo de red
  if(!response.ok){let detail='';try{const d=await response.json();detail=typeof d.error==='string'?`: ${d.error}`:''}catch{}throw Error(`Servicio meteorológico no disponible (HTTP ${response.status})${detail}.`)}
  return validateGrid(await response.json(),query)
}
