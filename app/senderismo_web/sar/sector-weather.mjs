import {cellEdges, VARIABLES, demoGrid, validateGrid, requestGrid} from './weather-grid.mjs'

// Local planar approximation; constant projection factor cancels in area weights.
function area(p){
  if(p.length<3)return 0
  const [x,y]=p[0];return Math.abs(p.reduce((sum,a,i)=>{const b=p[(i+1)%p.length];return sum+(a[0]-x)*(b[1]-y)-(b[0]-x)*(a[1]-y)},0))/2
}
function clip(p,axis,limit,greater){
  const out=[],inside=a=>greater?a[axis]>=limit:a[axis]<=limit
  for(let i=0;i<p.length;i++){
    const a=p[i],b=p[(i+1)%p.length],ai=inside(a),bi=inside(b)
    if(ai)out.push(a)
    if(ai!==bi){const t=(limit-a[axis])/(b[axis]-a[axis]);const c=[a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])];c[axis]=limit;out.push(c)}
  }return out
}
export function summarizeSector(sector,grid,region){
  const ring=sector?.geometry?.coordinates?.[0]
  if(sector?.geometry?.type!=='Polygon'||sector.geometry.coordinates.length!==1||!Array.isArray(ring)||ring.length<4||ring.some(p=>!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)))throw Error('Geometría de sector inválida.')
  const p=ring.slice();if(p[0][0]===p.at(-1)[0]&&p[0][1]===p.at(-1)[1])p.pop()
  const total=area(p);if(!(total>0))throw Error('Sector sin superficie.')
  const [w,s,e,n]=region, ys=cellEdges(grid.latitudes),xs=cellEdges(grid.longitudes)
  const minx=Math.min(...p.map(a=>a[0])),maxx=Math.max(...p.map(a=>a[0])),miny=Math.min(...p.map(a=>a[1])),maxy=Math.max(...p.map(a=>a[1]))
  let covered=0,valid=0,sum=0,min=Infinity,max=-Infinity;const cellIds=[]
  for(let i=0;i<grid.latitudes.length;i++){
    const y0=Math.max(s,Math.min(ys[i],ys[i+1])),y1=Math.min(n,Math.max(ys[i],ys[i+1]));if(y0>=y1||y1<=miny||y0>=maxy)continue
    for(let j=0;j<grid.longitudes.length;j++){
      const x0=Math.max(w,Math.min(xs[j],xs[j+1])),x1=Math.min(e,Math.max(xs[j],xs[j+1]));if(x0>=x1||x1<=minx||x0>=maxx)continue
      let q=clip(p,0,x0,true);q=clip(q,0,x1,false);q=clip(q,1,y0,true);q=clip(q,1,y1,false)
      const a=area(q);if(a<=total*1e-12)continue
      covered+=a;const value=grid.values[i][j];if(!Number.isFinite(value))continue
      valid+=a;sum+=value*a;min=Math.min(min,value);max=Math.max(max,value);cellIds.push(`${i}:${j}`)
    }
  }
  const percent=v=>Math.min(100,Math.max(0,100*v/total))
  return {min:valid?min:null,mean:valid?sum/valid:null,max:valid?max:null,coverage_pct:percent(covered),valid_pct:percent(valid),cell_count:cellIds.length,cell_ids:cellIds}
}
export const complete=s=>!!s&&s.valid_pct>=99.99&&s.mean!==null
export function sharedCells(a,b){const ids=new Set(a.cell_ids);return b.cell_ids.filter(id=>ids.has(id)).length}
export async function getField(query,region,signal,fetcher){
  if(!Object.hasOwn(VARIABLES,query.variable))throw Error('Variable no admitida.')
  return query.mode==='demo'?validateGrid(demoGrid(query,region),query):requestGrid(query,signal,fetcher)
}
export async function collectFields(queries,region,signal,fetcher,onProgress=()=>{}){
  const out=[]
  // Sequential pairs bound concurrent requests; no synthetic fallback on failures.
  for(let i=0;i<queries.length;i+=2){
    if(signal?.aborted)throw new DOMException('Cancelado','AbortError')
    const pair=await Promise.all(queries.slice(i,i+2).map(async query=>{
      try{return {query,grid:await getField(query,region,signal,fetcher)}}catch(e){if(signal?.aborted)throw e;return {query,error:e.message||String(e)}}
    }));out.push(...pair);onProgress(out.length,queries.length)
    if(signal?.aborted)throw new DOMException('Cancelado','AbortError')
    // Avoid repeatedly hitting an endpoint that is not yet deployed.
    if(i===0&&pair.every(r=>r.error?.includes('HTTP 404')))break
  }return out
}
