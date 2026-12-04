import test from 'node:test'
import assert from 'node:assert/strict'
import {mountSectorAnalysis} from './sector-weather-ui.mjs'
class El{
  constructor(){this.children=[];this.handlers={};this.value='';this.disabled=false;this.textContent=''}
  append(...nodes){this.children.push(...nodes);if(!this.value&&nodes[0]?.value)this.value=nodes[0].value}
  replaceChildren(){this.children=[];this.value=''}
  addEventListener(n,fn){this.handlers[n]=fn}
  removeEventListener(n){delete this.handlers[n]}
  fire(n,e){return this.handlers[n]?.(e)}
  setAttribute(){}
}
const text=n=>[n.textContent,...n.children.map(text)].join(' ')
test('panel demo calcula tablas, gráfica y reinicia al cambiar misión u hora',async()=>{
  const root=new El(),weather=new El(),nodes=new Map(),get=id=>{if(!nodes.has(id))nodes.set(id,new El());return nodes.get(id)};root.querySelector=get
  const container={querySelector:id=>id==='#ag-sector-weather'?root:weather}
  const previous=globalThis.document;globalThis.document={createElement:()=>new El(),createElementNS:()=>new El()}
  let mission={search_plan:{sectors:[{id:'S-1-1',geometry:{type:'Polygon',coordinates:[[[.1,.1],[.4,.1],[.4,.4],[.1,.4],[.1,.1]]]}}]}}
  const time='2026-12-01T20:00:00Z';const ui=mountSectorAnalysis(container,{getMission:()=>mission,getQuery:()=>({mode:'demo',source:'ia',variable:'temperature_c',time}),getTimes:()=>[time,'2026-12-02T00:00:00Z'],region:[0,0,2,2]})
  try{
    await get('#ag-q-snapshot').fire('click');assert.match(text(get('#ag-q-output')),/Resumen de sectores/);assert.match(text(get('#ag-q-output')),/S-1-1/);assert.match(text(get('#ag-q-output')),/SINTÉTICOS/);assert.match(text(get('#ag-q-output')),/Modelo media:/);assert.match(text(get('#ag-q-output')),/GFS media:/)
    await get('#ag-q-series').fire('click');assert.match(text(get('#ag-q-output')),/Evolución/);assert.match(text(get('#ag-q-output')),/Modelo media/)
    weather.fire('input',{target:{id:'ag-w-hour'}});assert.equal(get('#ag-q-output').children.length,0)
    mission=null;ui.refresh();assert.equal(get('#ag-q-snapshot').disabled,true)
  }finally{ui.dispose();globalThis.document=previous}
})
