import test from 'node:test'
import assert from 'node:assert/strict'
import {isSarPage,resolveMission,rememberMission,createHashGuard} from './navigation.mjs'
const storage = () => { const values=new Map();return {getItem:k=>values.get(k)??null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)} }
const missions=[{id:'a'},{id:'b'},{id:'con espacio'}]
test('only SAR routes activate SAR navigation',()=>{for(const p of ['sar','sar-sos','sar-misiones','sar-mapa','sar-meteo','sar-mas'])assert.ok(isSarPage(p));for(const p of ['inicio','mas','ventanas','perfiles','sar-inventado'])assert.ok(!isSarPage(p))})
test('explicit mission takes precedence over remembered mission',()=>{const s=storage();rememberMission('b',s);assert.equal(resolveMission(missions,'a',s),'a');assert.equal(resolveMission(missions,'con%20espacio',s),'con espacio')})
test('map and weather reuse selection without explicit mission',()=>{const s=storage();rememberMission('b',s);assert.equal(resolveMission(missions,undefined,s),'b');assert.equal(resolveMission(missions,'',s),'b')})
test('deleted or invalid selection falls back without crashing',()=>{const s=storage();rememberMission('deleted',s);assert.equal(resolveMission(missions,'%zz',s),'a');assert.equal(resolveMission([],undefined,s),null)})
test('storage failure still supports in-session selection',()=>{const s={getItem(){throw Error('blocked')},setItem(){throw Error('blocked')}};rememberMission('b',s);assert.equal(resolveMission(missions,undefined,s),'b')})
test('cancel dirty navigation restores previous route and does not allow disposal',()=>{const g=createHashGuard('#sar-mapa/a');let restored;assert.equal(g.allow('#sar-meteo',true,()=>false,h=>restored=h),false);assert.equal(restored,'#sar-mapa/a')})
test('accept dirty navigation and update current route',()=>{const g=createHashGuard('#sar-mapa');assert.equal(g.allow('#sar',true,()=>true,()=>assert.fail()),true);g.accept('#sar');let restored;g.allow('#sar-mas',true,()=>false,h=>restored=h);assert.equal(restored,'#sar')})
test('clean navigation does not ask; identical dirty hash does not remount',()=>{const g=createHashGuard('#sar-mapa');assert.equal(g.allow('#sar',false,()=>assert.fail(),()=>assert.fail()),true);assert.equal(g.allow('#sar-mapa',true,()=>assert.fail(),()=>assert.fail()),false)})
