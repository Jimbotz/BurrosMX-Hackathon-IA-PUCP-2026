// Geometría WGS84. Aproximación local equirectangular para superficies regionales.
export const REGION = [-77.96, -10.02, -77.04, -8.87]
const R = 6371.0088, rad = Math.PI / 180, EPS = 1e-12
export const inRegion = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite) && p[0]>=REGION[0] && p[0]<=REGION[2] && p[1]>=REGION[1] && p[1]<=REGION[3]

export function sectorGeoJSON(missionId, sectors) {
  return {
    type: 'FeatureCollection',
    features: sectors.map(({id, geometry, area_km2}) => ({
      type: 'Feature', geometry, properties: {id, mission_id: missionId, area_km2}
    }))
  }
}
const same = (a,b) => Math.abs(a[0]-b[0])<EPS && Math.abs(a[1]-b[1])<EPS
const cross = (a,b,c) => (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
function clean(points) {
  const out = []
  for (const p of points) if (!out.length || !same(out.at(-1),p)) out.push([...p])
  if (out.length>1 && same(out[0],out.at(-1))) out.pop()
  return out
}
function area(points, lat0) {
  if (points.length<3) return 0
  const [x0,y0]=points[0], k=R*rad, c=Math.cos(lat0*rad)
  const xy=points.map(([x,y])=>[(x-x0)*k*c,(y-y0)*k])
  return Math.abs(xy.reduce((s,p,i)=>{const q=xy[(i+1)%xy.length];return s+p[0]*q[1]-q[0]*p[1]},0))/2
}
function polygon(points) { return {type:'Polygon',coordinates:[[...points.map(p=>[...p]),[...points[0]]]]} }
function validate(input) {
  if (!Array.isArray(input) || input.length>65 || !input.every(inRegion)) throw Error('Los vértices deben estar dentro de la cobertura regional (máximo 64).')
  const p=clean(input)
  if(p.length<3 || p.length>64) throw Error('Marca entre 3 y 64 vértices distintos.')
  if(p.some((a,i)=>p.slice(i+1).some(b=>same(a,b)))) throw Error('No repitas vértices.')
  // Cada arista de un polígono convexo debe dejar todos los demás puntos del mismo lado.
  let orientation=0
  for(let i=0;i<p.length;i++) {
    const a=p[i],b=p[(i+1)%p.length]
    for(let j=0;j<p.length;j++) {
      const v=cross(a,b,p[j]); if(Math.abs(v)<=EPS) continue
      const sign=Math.sign(v)
      if(orientation && sign!==orientation) throw Error('Dibuja un polígono convexo, sin cruces ni entrantes.')
      orientation=sign
    }
  }
  if(!orientation) throw Error('El área no puede ser una línea.')
  // Elimina vértices colineales para que el anillo no tenga retrocesos.
  const strict=p.filter((b,i)=>Math.abs(cross(p[(i+p.length-1)%p.length],b,p[(i+1)%p.length]))>EPS)
  if(strict.length!==p.length) throw Error('Evita vértices colineales o retrocesos.')
  return orientation<0?p.reverse():p
}
function clip(points, axis, limit, greater) {
  if(!points.length) return []
  const inside=p=>greater?p[axis]>=limit:p[axis]<=limit
  const out=[]
  for(let i=0;i<points.length;i++) {
    const a=points[i], b=points[(i+1)%points.length], ai=inside(a), bi=inside(b)
    if(ai) out.push(a)
    if(ai!==bi) {const t=(limit-a[axis])/(b[axis]-a[axis]);const p=[a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])];p[axis]=limit;out.push(p)}
  }
  return clean(out)
}
export function buildSearchPlan(vertices, grid=3) {
  if(![2,3,4,5].includes(grid)) throw Error('Selecciona una cuadrícula de 2 a 5 divisiones.')
  const p=validate(vertices)
  const xs=p.map(a=>a[0]), ys=p.map(a=>a[1]);const w=Math.min(...xs),e=Math.max(...xs),s=Math.min(...ys),n=Math.max(...ys),lat0=(s+n)/2
  const area_km2=area(p,lat0)
  if(area_km2<0.0001) throw Error('El área es demasiado pequeña (mínimo 100 m²).')
  const sectors=[]
  for(let row=0;row<grid;row++) for(let col=0;col<grid;col++) {
    const x0=w+(e-w)*col/grid,x1=w+(e-w)*(col+1)/grid,y0=n-(n-s)*(row+1)/grid,y1=n-(n-s)*row/grid
    let q=clip(p,0,x0,true);q=clip(q,0,x1,false);q=clip(q,1,y0,true);q=clip(q,1,y1,false)
    const a=area(q,lat0)
    if(q.length>=3 && a>1e-9) sectors.push({id:`S-${row+1}-${col+1}`,geometry:polygon(q),area_km2:a})
  }
  return {geometry:polygon(p),area_km2,grid,sectors}
}
