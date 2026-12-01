import test from 'node:test'
import assert from 'node:assert/strict'
import { createMissionStore, normalizeMission } from './mission-store.mjs'
const sample = {title:'Prueba', type:'missing', status:'planned', latitude:'-9.1', longitude:'-77.6'}
function memory() { const data = new Map(); return {getItem:k=>data.get(k)??null,setItem:(k,v)=>data.set(k,v)} }
test('crea, recupera, edita y elimina una misión', () => {
  const storage = memory(); const store = createMissionStore(storage, ()=>'id-1')
  const m = store.save(sample); assert.equal(m.latitude,-9.1)
  const reopened = createMissionStore(storage); assert.equal(reopened.list().length,1)
  const updated = reopened.save({...sample,status:'active'},m.id); assert.equal(updated.id,m.id); assert.equal(updated.created_at,m.created_at)
  reopened.remove(m.id); assert.deepEqual(reopened.list(),[])
})
test('rechaza coordenadas incompletas y fuera de rango',()=>{
  assert.throws(()=>normalizeMission({...sample,longitude:''}))
  assert.throws(()=>normalizeMission({...sample,latitude:91}))
})
test('permite coordenadas desconocidas',()=>{
  const result=normalizeMission({...sample,latitude:'',longitude:''});assert.equal(result.latitude,null);assert.equal(result.longitude,null)
})
test('rechaza estados y títulos inválidos',()=>{
  assert.throws(()=>normalizeMission({...sample,status:'fake'}));assert.throws(()=>normalizeMission({...sample,title:' '}))
})
