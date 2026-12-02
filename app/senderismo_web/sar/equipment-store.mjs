const KEY='andesguard:sar:equipment:v1'
export const TYPES={drone:'Dron',ground:'Brigada terrestre'}
export function validateEquipment(input){
  const name=String(input.name??'').trim(),type=input.type
  if(!name||name.length>80||!Object.hasOwn(TYPES,type))throw Error('Indica un nombre (hasta 80 caracteres) y tipo válidos.')
  const p={name,type}
  for(const k of ['tmin','tmax','humidity','wind']){
    const v=input[k]; if(v==null||String(v).trim()===''||!Number.isFinite(Number(v)))throw Error('Completa todos los límites numéricos.')
    p[k]=Number(v)
  }
  if(p.tmin>p.tmax||p.humidity<0||p.humidity>100||p.wind<0)throw Error('Revisa el intervalo de temperatura, humedad 0–100% y viento no negativo.')
  return p
}
export function createEquipmentStore(storage=globalThis.localStorage){
  function list(){const raw=storage.getItem(KEY);if(raw===null)return [];const a=JSON.parse(raw);if(!Array.isArray(a))throw Error('Almacenamiento de equipos inválido.');return a}
  function write(a){storage.setItem(KEY,JSON.stringify(a))}
  return {list,save(input,id){const p=validateEquipment(input),a=list();if(id&&!a.some(x=>x.id===id))throw Error('Perfil inexistente.');const saved={...p,id:id??(globalThis.crypto?.randomUUID?.()??`${Date.now()}-${Math.random().toString(36).slice(2)}`)};write([...a.filter(x=>x.id!==saved.id),saved]);return saved},remove(id){write(list().filter(x=>x.id!==id))}}
}
