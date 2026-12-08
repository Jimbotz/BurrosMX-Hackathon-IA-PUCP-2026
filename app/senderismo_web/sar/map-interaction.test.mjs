import test from 'node:test'
import assert from 'node:assert/strict'
import {resolveSector,sectorStyle,mapControls,cardSummary} from './map-interaction.mjs'
test('conserva selección válida y descarta sector inexistente',()=>{assert.equal(resolveSector([{id:'S-1-1'}],'S-1-1'),'S-1-1');assert.equal(resolveSector([{id:'S-1-2'}],'S-1-1'),null);assert.equal(resolveSector(),null)})
test('resalta sector con contorno sin ocultar meteorología',()=>{assert.ok(sectorStyle(true,true).weight>sectorStyle(false,true).weight);assert.ok(sectorStyle(true,true).fillOpacity<sectorStyle(true,false).fillOpacity)})
test('sin misión todas las acciones de edición quedan deshabilitadas',()=>{assert.ok(Object.values(mapControls()).every(v=>!v))})
test('consulta meteorológica nunca permite edición',()=>{assert.ok(Object.values(mapControls({hasMission:true,weatherOnly:true,dirty:true,hasPlan:true,mode:'draw',vertexCount:4})).every(v=>!v))})
test('dibujo permite deshacer y finalizar solo con suficientes vértices',()=>{const c=n=>mapControls({hasMission:true,mode:'draw',vertexCount:n,dirty:true});assert.equal(c(0).undo,false);assert.equal(c(2).finish,false);assert.equal(c(3).finish,true);assert.equal(c(3).save,false);assert.equal(c(3).draw,false);assert.equal(c(3).clear,true)})
test('guardar cambios requiere misión, coordenadas válidas y cambios; exportar solo plan guardado',()=>{const c=x=>mapControls({hasMission:true,hasPlan:true,...x});assert.equal(c({dirty:true}).save,true);assert.equal(c({dirty:true}).export,false);assert.equal(c({dirty:true,outside:true}).save,false);assert.equal(c({dirty:false}).export,true)})
test('tarjeta muestra medias, conserva ceros y no inventa valores faltantes',()=>{assert.equal(cardSummary(['Sector','Modelo mín / media / máx','GFS mín / media / máx'],['S','-1 / 0 / 1','—']),'Modelo media: 0 · GFS media: —');assert.equal(cardSummary(['Hora','Modelo media','GFS media'],['03:00','—','0.0']),'Modelo media: — · GFS media: 0.0')})

test('mapa operativo integra selección, dibujo, guardado y ampliación sin perder misión',async()=>{
  const {mountSearchMap}=await import('./search-map.mjs');const {createMissionStore}=await import('./mission-store.mjs')
  class El{constructor(){this.value='';this.children=[];this.handlers={};this.attrs={};this.classList={toggle:(k,v)=>{this.expanded=v}}}append(...a){this.children.push(...a);if(!this.value&&a[0]?.value)this.value=a[0].value}replaceChildren(){this.children=[]}setAttribute(k,v){this.attrs[k]=v}addEventListener(k,f){this.handlers[k]=f}fire(k){this.handlers[k]?.({target:this})}}
  const nodes=new Map(),get=k=>{if(!nodes.has(k))nodes.set(k,new El());return nodes.get(k)};const container={querySelector:get}
  const memory=new Map(),storage={getItem:k=>memory.get(k)??null,setItem:(k,v)=>memory.set(k,v),removeItem:k=>memory.delete(k)}
  const store=createMissionStore(storage,()=> 'test-mission');store.save({title:'Misión',type:'missing',status:'active',latitude:-9,longitude:-77.6})
  const handlers={};let resized=0,removed=0,centered=0,frameFn
  const map={options:{},getSize:()=>({x:0,y:0}),fitBounds(){centered++;return this},setView(){return this},on(k,f){handlers[k]=f},invalidateSize(){resized++},remove(){removed++}}
  const layer=()=>({addTo(){return this},bindTooltip(){return this},on(){return this},getBounds(){return []},setStyle(){return this},clearLayers(){}})
  const L={latLngBounds:()=>[],map:()=>map,tileLayer:layer,layerGroup:layer,control:{scale:layer},geoJSON:layer,circleMarker:layer,polyline:layer}
  const globals={document:{createElement:()=>new El()},localStorage:storage,L,confirm:()=>true,requestAnimationFrame:f=>{frameFn=f;return 1},cancelAnimationFrame:()=>{frameFn=null}}
  const original=Object.fromEntries(Object.keys(globals).map(k=>[k,Object.getOwnPropertyDescriptor(globalThis,k)]))
  for(const [k,v] of Object.entries(globals))Object.defineProperty(globalThis,k,{value:v,configurable:true,writable:true})
  try{
    const dispose=mountSearchMap(container,'test-mission');assert.match(get('#ag-map-message').textContent,/Selecciona/)
    get('#ag-draw-area').fire('click');assert.equal(dispose.hasUnsavedChanges(),true)
    for(const [lng,lat] of [[-77.61,-9.01],[-77.59,-9.01],[-77.59,-8.99],[-77.61,-8.99]])handlers.click({latlng:{lng,lat}})
    get('#ag-finish-area').fire('click');assert.match(get('#ag-area-summary').textContent,/9 sectores/)
    get('#ag-sector-list').children[0].fire('click');assert.match(get('#ag-map-selection').textContent,/S-1-1/);assert.equal(get('#ag-sector-list').children[0].attrs['aria-pressed'],'true')
    get('#ag-map-expand').fire('click');frameFn();assert.equal(resized,1);assert.equal(get('#ag-search-map').expanded,true)
    get('#ag-map-center').fire('click');assert.ok(centered>2);assert.equal(dispose.hasUnsavedChanges(),true)
    get('#ag-save-plan').fire('click');assert.equal(dispose.hasUnsavedChanges(),false);assert.equal(store.list()[0].search_plan.sectors.length,9)
    dispose();assert.equal(removed,1)
  }finally{for(const [k,v] of Object.entries(original)){if(v)Object.defineProperty(globalThis,k,v);else delete globalThis[k]}}
})
