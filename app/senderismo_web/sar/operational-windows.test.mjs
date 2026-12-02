import test from 'node:test'
import assert from 'node:assert/strict'
import {evaluateHour,intervals,horizon,analyzeWindows} from './operational-windows.mjs'
const p={name:'Dron ficticio',type:'drone',tmin:-5,tmax:35,humidity:85,wind:8}
const field=(min,max,opts={})=>({stats:{min,max,mean:(min+max)/2,valid_pct:100,...opts},stale:false})
const good=()=>({temperature_c:field(-5,35),humidity_pct:field(30,85),wind_speed_mps:field(0,8)})
const region=[-77.96,-10.02,-77.04,-8.87],sector={id:'S-1-1',geometry:{type:'Polygon',coordinates:[[[-77.7,-9.2],[-77.6,-9.2],[-77.6,-9.1],[-77.7,-9.1],[-77.7,-9.2]]]}}
const times=horizon('historico')
test('ventanas: límites inclusivos',()=>assert.equal(evaluateHour(good(),p).state,'compatible'))
test('ventanas: utiliza extremos no media',()=>{const f=good();f.wind_speed_mps=field(0,9);assert.equal(evaluateHour(f,p).state,'outside')})
test('ventanas: datos ausentes, antiguos y cobertura parcial no evaluables',()=>{for(const bad of [undefined,{...field(0,8),stale:true},field(0,8,{valid_pct:99}),field(-1,8)]){const f=good();f.wind_speed_mps=bad;assert.equal(evaluateHour(f,p).state,'unknown')}})
test('ventanas: dato faltante prevalece sobre incumplimiento conocido',()=>{const f=good();f.wind_speed_mps=undefined;f.temperature_c=field(-6,35);const r=evaluateHour(f,p);assert.equal(r.state,'unknown');assert.equal(r.reasons.length,2)})
test('ventanas: intervalos no cruzan huecos ni estados desconocidos',()=>{const rows=[0,1,2,3,5,6].map((i,j)=>({time:times[i],state:j===2?'unknown':'compatible'}));assert.deepEqual(intervals(rows).map(r=>r.samples),[2,1,2])})
test('ventanas: 24 horas y comienzo histórico Perú',()=>{assert.equal(times.length,24);assert.equal(times[0],'2024-07-15T05:00:00.000Z');assert.equal(horizon('vivo',new Date('2026-12-02T08:16:00Z'))[0],'2026-12-02T08:00:00.000Z')})
test('ventanas: demo 24 horas, ambas fuentes, sin red',async()=>{let progress;const r=await analyzeWindows({sector,profile:p,mode:'demo',times,region,fetcher:()=>assert.fail('no debe acceder a red'),onProgress:(n,t)=>progress=[n,t]});assert.equal(r.rows.ia.length,24);assert.equal(r.rows.gfs.length,24);assert.deepEqual(progress,[144,144]);assert.ok(r.rows.ia.every(x=>x.state!=='unknown'))})
for (const status of [404, 503]) {
  test(`ventanas: HTTP ${status} inicial detiene el lote sin sustituir los datos`, async () => {
    let calls = 0
    const result = await analyzeWindows({
      sector, profile:p, mode:'vivo', times:times.slice(0, 2), region,
      fetcher: async () => {
        calls++
        return {ok:false, status, json:async()=>({error:'No disponible'})}
      }
    })
    assert.equal(calls, 2)
    assert.ok(result.unavailable)
    assert.ok(result.rows.ia.every(row=>row.state==='unknown'))
    assert.equal(result.intervals.ia.length, 0)
  })
}
test('ventanas: HTML del WebView no se interpreta como pronóstico',async()=>{let calls=0;const r=await analyzeWindows({sector,profile:p,mode:'vivo',times:times.slice(0,2),region,fetcher:async()=>{calls++;return {ok:true,headers:{get:()=> 'text/html'}}}});assert.equal(calls,2);assert.ok(r.unavailable);assert.equal(r.intervals.gfs.length,0)})
test('ventanas: cancelación detiene el lote',async()=>{const controller=new AbortController();await assert.rejects(analyzeWindows({sector,profile:p,mode:'demo',times,region,signal:controller.signal,onProgress:()=>controller.abort()}),{name:'AbortError'})})

test('ventanas y equipos conservan la navegación SAR',async()=>{const {isSarPage}=await import('./navigation.mjs');assert.ok(isSarPage('sar-ventanas'));assert.ok(isSarPage('sar-equipos'));assert.ok(!isSarPage('ventanas'))})
