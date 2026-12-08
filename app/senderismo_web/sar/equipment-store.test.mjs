import test from 'node:test'
import assert from 'node:assert/strict'
import {createEquipmentStore,validateEquipment} from './equipment-store.mjs'
const sample={name:'Dron ficticio',type:'drone',tmin:'-5',tmax:'35',humidity:'85',wind:'8'}
const storage=()=>{const m=new Map();return {getItem:k=>m.get(k)??null,setItem:(k,v)=>m.set(k,v)}}
test('perfiles: guarda, recupera, edita y elimina',()=>{const s=storage(),a=createEquipmentStore(s),p=a.save(sample);assert.equal(createEquipmentStore(s).list()[0].wind,8);a.save({...sample,wind:9},p.id);assert.equal(a.list().length,1);assert.equal(a.list()[0].wind,9);a.remove(p.id);assert.equal(a.list().length,0)})
test('perfiles: rechaza campos vacíos y no finitos',()=>{for(const v of ['',null,Infinity,'foo'])assert.throws(()=>validateEquipment({...sample,wind:v}))})
test('perfiles: rechaza rango invertido, HR y viento inválidos',()=>{for(const p of [{tmin:36},{humidity:101},{humidity:-1},{wind:-1},{type:'otro'},{name:' '}])assert.throws(()=>validateEquipment({...sample,...p}))})
test('perfiles: conserva almacenamiento cuando la validación falla',()=>{const a=createEquipmentStore(storage());a.save(sample);assert.throws(()=>a.save({...sample,wind:-1}));assert.equal(a.list().length,1)})
