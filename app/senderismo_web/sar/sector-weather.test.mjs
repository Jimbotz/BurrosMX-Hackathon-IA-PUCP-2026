import test from 'node:test'
import assert from 'node:assert/strict'
import {summarizeSector,complete,sharedCells,collectFields} from './sector-weather.mjs'
const region=[0,0,2,2],grid={latitudes:[.5,1.5],longitudes:[.5,1.5],values:[[10,30],[50,70]]}
const box=(x0,y0,x1,y1)=>({geometry:{type:'Polygon',coordinates:[[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]]}})
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-8,`${a} != ${b}`)
test('pondera por área de intersección, no por número de celdas',()=>{const r=summarizeSector(box(.5,0,2,1),grid,region);near(r.mean,70/3);assert.equal(r.min,10);assert.equal(r.max,30);assert.equal(r.cell_count,2);near(r.valid_pct,100)})
test('respeta latitudes descendentes',()=>{const r=summarizeSector(box(0,0,1,1),{...grid,latitudes:[1.5,.5],values:[[50,70],[10,30]]},region);assert.equal(r.mean,10)})
test('cobertura total y válida se distinguen, null no equivale a cero',()=>{const r=summarizeSector(box(0,0,2,1),{...grid,values:[[10,null],[50,70]]},region);near(r.coverage_pct,100);near(r.valid_pct,50);assert.equal(r.mean,10);assert.equal(complete(r),false)})
test('sin cobertura devuelve null y no cero',()=>{const r=summarizeSector(box(3,0,4,1),grid,region);assert.equal(r.mean,null);assert.equal(r.valid_pct,0);assert.equal(r.cell_count,0)})
test('sectores pequeños comparten una celda y el mismo valor',()=>{const a=summarizeSector(box(.1,.1,.3,.3),grid,region),b=summarizeSector(box(.4,.4,.7,.7),grid,region);assert.equal(sharedCells(a,b),1);assert.equal(a.mean,b.mean)})
test('contacto por borde sin área no cuenta como celda',()=>{assert.equal(summarizeSector(box(0,0,1,1),grid,region).cell_count,1)})
test('no sustituye HTTP 404 por datos demo y detiene lote',async()=>{const q={mode:'vivo',source:'ia',variable:'temperature_c',time:'2026-12-01T20:00:00Z'};let calls=0;const r=await collectFields([q,{...q,source:'gfs'},q],region,undefined,async()=>{calls++;return {ok:false,status:404,json:async()=>({})}});assert.equal(calls,2);assert.ok(r.every(x=>!x.grid&&x.error.includes('404')))})
test('modo demo explícito no llama al backend',async()=>{const r=await collectFields([{mode:'demo',source:'ia',variable:'temperature_c',time:'2026-12-01T20:00:00Z'}],region,undefined,()=>{throw Error('No debe llamar')});assert.equal(r[0].grid.meta.mode,'demo')})
test('cobertura parcial del dominio se informa',()=>{const r=summarizeSector(box(-1,0,1,1),grid,region);near(r.coverage_pct,50);near(r.valid_pct,50)})
