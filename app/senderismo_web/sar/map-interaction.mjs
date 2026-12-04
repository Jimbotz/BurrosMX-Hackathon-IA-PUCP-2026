// UI-only helpers: no geometry, mission persistence or forecast modification.
export function resolveSector(sectors=[],id=null){return sectors.some(s=>s.id===id)?id:null}
export function sectorStyle(selected,weatherOnly){return {color:selected?'#ffd36a':'#e5f2ef',weight:selected?3.5:1.5,fillColor:selected?'#e9b34e':'#21a79b',fillOpacity:selected?(weatherOnly?.12:.32):(weatherOnly?.06:.25)}}
export function mapControls({hasMission=false,mode='idle',vertexCount=0,hasPlan=false,dirty=false,outside=false,weatherOnly=false}={}){
  const editable=hasMission&&!weatherOnly, drawing=mode==='draw'
  return {mark:editable&&!drawing,draw:editable&&!drawing,undo:editable&&drawing&&vertexCount>0,finish:editable&&drawing&&vertexCount>=3,clear:editable&&(hasPlan||drawing),save:editable&&!drawing&&!outside&&dirty,export:editable&&hasPlan&&!dirty,grid:editable}
}
export function cardSummary(headers,row){
  const ia=headers.indexOf('Modelo mín / media / máx'),gfs=headers.indexOf('GFS mín / media / máx')
  if(ia>=0&&gfs>=0){const mean=v=>String(v).split(' / ')[1]??'—';return `Modelo media: ${mean(row[ia])} · GFS media: ${mean(row[gfs])}`}
  const a=headers.indexOf('Modelo media'),b=headers.indexOf('GFS media')
  return a>=0&&b>=0?`Modelo media: ${row[a]} · GFS media: ${row[b]}`:'Ver detalles'
}
