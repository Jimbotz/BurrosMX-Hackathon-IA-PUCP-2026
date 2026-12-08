import {getField,summarizeSector,complete} from './sector-weather.mjs'
import {validateEquipment} from './equipment-store.mjs'
export const SOURCES=['ia','gfs']
export const VARS=['temperature_c','humidity_pct','wind_speed_mps']
export function horizon(mode,now=new Date()){
  const start=mode==='historico'?Date.parse('2024-07-15T05:00:00Z'):Math.floor(+now/3600000)*3600000
  return Array.from({length:24},(_,i)=>new Date(start+i*3600000).toISOString())
}
export function evaluateHour(fields,p){
  const unknown=[],outside=[]
  for(const v of VARS){
    const f=fields?.[v],s=f?.stats
    if(!f||f.error||f.stale!==false||!complete(s)||!Number.isFinite(s.min)||!Number.isFinite(s.max)||s.min>s.max||(v==='humidity_pct'&&(s.min<0||s.max>100))||(v==='wind_speed_mps'&&s.min<0)){
      unknown.push(`${v}: ${f?.error??'datos ausentes, antiguos, inválidos o cobertura insuficiente'}`);continue
    }
    if(v==='temperature_c'&&(s.min<p.tmin||s.max>p.tmax))outside.push('Temperatura')
    if(v==='humidity_pct'&&s.max>p.humidity)outside.push('Humedad')
    if(v==='wind_speed_mps'&&s.max>p.wind)outside.push('Viento')
  }
  return {state:unknown.length?'unknown':outside.length?'outside':'compatible',reasons:[...unknown,...outside.map(x=>`${x}: fuera de límites`)]}
}
export function intervals(rows){
  const out=[];let current=null
  for(const row of rows){
    if(row.state!=='compatible'){current=null;continue}
    if(current&&Date.parse(row.time)-Date.parse(current.end)===3600000){current.end=row.time;current.samples++}
    else{current={start:row.time,end:row.time,samples:1};out.push(current)}
  }return out
}
export async function analyzeWindows({sector,profile,mode,times,region,signal,fetcher,onProgress=()=>{}}){
  const p=validateEquipment(profile)
  if(!['demo','vivo','historico'].includes(mode))throw Error('Modo inválido.')
  if(!Array.isArray(times)||!times.length||times.length>24||times.some((t,i)=>!Number.isFinite(Date.parse(t))||(i&&Date.parse(t)-Date.parse(times[i-1])!==3600000)))throw Error('Horizonte inválido.')
  const check=()=>{if(signal?.aborted)throw new DOMException('Cancelado','AbortError')}
  const rows={ia:[],gfs:[]};let done=0,unavailable=false
  const checkedFetch=async (...args)=>{
    const response=await (fetcher??globalThis.fetch)(...args)
    const type=response.headers?.get?.('content-type')
    if(response.ok&&type&&!/json/i.test(type))throw Error('Servicio no disponible: respuesta no JSON.')
    return response
  }
  for(const time of times){
    const fields={ia:{},gfs:{}};check()
    for(const variable of VARS){
      await Promise.all(SOURCES.map(async source=>{
        if(unavailable){fields[source][variable]={error:'Servicio no disponible; consulta detenida'};return}
        try {
          const grid = await getField({source,mode,variable,time},region,signal,checkedFetch)
          check()
          fields[source][variable] = {
            stats: summarizeSector(sector,grid,region),
            stale: grid.meta.stale,
            interpolated: grid.meta.interpolated,
            resolution: grid.meta.resolution_km,
            model: grid.meta.model_version,
            gfs_source: grid.meta.gfs_source ?? grid.meta.data_source, // data_source: nombre en app/weather (WEATHER_API.md)
            notice: grid.meta.notice
          }
        }
        catch(e){check();fields[source][variable]={error:e.message??String(e)}}
      }));check()
      if(done===0&&SOURCES.every(s=>/HTTP (404|503)|respuesta no JSON|No hay conexión/.test(fields[s][variable].error??'')))unavailable=true
      done+=2;onProgress(done,times.length*6)
    }
    for(const source of SOURCES)rows[source].push({time,fields:fields[source],...evaluateHour(fields[source],p)})
    // Yield to rendering and cancellation, including synchronous synthetic data.
    await new Promise(resolve=>setTimeout(resolve,0));check()
  }
  return {rows,intervals:Object.fromEntries(SOURCES.map(s=>[s,intervals(rows[s])])),unavailable}
}
