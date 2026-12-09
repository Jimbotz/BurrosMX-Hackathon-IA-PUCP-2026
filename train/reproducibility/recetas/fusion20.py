"""FUSION20: read-only OOF blend audit; no training, EC2 operations or Kaggle submissions."""
import argparse, csv, hashlib, json, subprocess, zipfile
from pathlib import Path
import numpy as np
NORM=np.array([25.360,2.0652,2.6776,2.0876],np.float64)
S3='s3://burrosmx-p17b-793bb265/artifacts/night19-20261205T082712Zafb33'
# Fixed shortlist from the completed campaign reports, before inspecting joint prediction errors.
GROUPS={
 'warp_uv': [('warp','uv128_kd15'),('warp','uv128_low30')],
 'uv256': [('cloudB','uv256_ctrl'),('cloudB','uv256_kd15'),('cloudB','uv256_low30'),('cloudB','uv256_kd30')],
 'dual256': [('cloudA','dual256_ctrl'),('cloudA','dual256_kd15'),('cloudA','dual256_low30'),('cloudA','dual256_kd30')],
 'uv128_reserve':[('cloudB','uv128reserve_kd30')],
 'rh':[('local','rh128_kd15'),('local','rh128_low30'),('local','rh128_kd30')],
 'thermo':[('local','thermo128_kd15'),('local','thermo128_low30')],
}
VARS={'warp_uv':[2,3],'uv256':[2,3],'dual256':[2,3],'uv128_reserve':[2,3],'rh':[0],'thermo':[0,1]}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def readcsv(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rmse(p,y):return np.sqrt(np.mean((p.astype(np.float64)-y)**2,axis=(0,1,2)))
def score(p,y):return float(1-np.mean(rmse(p,y)/NORM))
def mean(ps):return np.mean(ps,axis=0,dtype=np.float64).astype(np.float32)
def blend(b,groups,recipe):
 out=b.copy();used=np.zeros(4)
 for group,weight,cols in recipe:
  if group not in groups:raise KeyError(group)
  used[cols]+=weight
  out[...,cols]+=weight*(groups[group][...,cols]-b[...,cols])
 assert (used<=1+1e-9).all()
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--ml',type=Path,required=True);ap.add_argument('--aws',type=Path,required=True);ap.add_argument('--download',action='store_true');a=ap.parse_args()
 ml=a.ml.resolve();aws=a.aws.resolve();h=ml/'night19';out=ml/'FUSION20_audit';out.mkdir(exist_ok=True);cache=aws/'night19'/'fusion20_val';cache.mkdir(exist_ok=True)
 m=json.loads((h/'manifest.json').read_text());plan=json.loads((h/'plan.json').read_text())
 assert sha(ml/'data/train.npz')==m['data']['train.npz'],'train hash'
 for fn,digest in m['refs'].items():assert sha(h/fn)==digest,fn
 with np.load(ml/'data/train.npz',allow_pickle=False) as z:t=z['times'].astype(str);Y=z['Y']
 refs={}
 for f in (0,1,2):
  lo,hi=plan['folds'][str(f)];full=t[(t>=lo)&(t<hi)];mask=np.array([int(x[-2:])%3==0 for x in full]);ts=full[mask]
  with np.load(h/('fusion12_ref.npz' if f in (0,1) else 'proxy_oof.npz'),allow_pickle=False) as z:
   assert np.array_equal(ts,z[f't{f}']);b=z[f'p{f}']
  y=Y[np.flatnonzero((t>=lo)&(t<hi))[mask]];refs[f]=(full,mask,b,y)
 print('BASELINES', {f:score(v[2],v[3]) for f,v in refs.items()},flush=True)
 src={'warp':readcsv(ml/'WARP18_local/summary.csv'),'local':readcsv(h/'results/local/summary.csv')}
 for lane in ('cloudA','cloudB'):src[lane]=readcsv(aws/'night19'/'resultados'/f'{lane}_summary.csv')
 def index(lane,mode):
  result={}
  for r in src[lane]:
   tag=r.get('mode') if lane=='warp' else r['family']+'_'+r['variant']
   if tag==mode and r.get('status','ok')=='ok' and r['fold'] in ('0','1','2'):
    k=(int(r['fold']),int(r['seed']));assert k not in result,(lane,mode,k);result[k]=r
  return result
 def obtain(lane,r):
  name=r['name'];assert name.isalnum() or all(c.isalnum() or c=='_' for c in name)
  if lane=='warp':d=ml/'train/runs'/name
  elif lane=='local':d=h/'train/runs'/name
  else:
   d=cache/lane/name;d.mkdir(parents=True,exist_ok=True)
   for fn in ('val_pred.npy','val_times.npy','DONE','args.json'):
    p=d/fn
    if not p.exists():
     if not a.download:raise FileNotFoundError(f'{p}; rerun with --download')
     tmp=d/(fn+'.part');subprocess.run(['aws','--profile','taller','--region','us-east-1','s3','cp',f'{S3}/{lane}/runs/{name}/{fn}',str(tmp),'--only-show-errors'],check=True);tmp.replace(p)
  assert (d/'DONE').is_file(),name
  cfg=json.loads((d/'args.json').read_text());assert cfg['name']==name and cfg['seed']==int(r['seed']) and cfg['fold']==int(r['fold']) and not cfg['full'],name
  if r.get('pred_sha256'):assert sha(d/'val_pred.npy')==r['pred_sha256'],name+' hash mismatch'
  f=int(r['fold']);full,mask,b,y=refs[f];ts=np.load(d/'val_times.npy',allow_pickle=False).astype(str);assert np.array_equal(ts,full),name+' times'
  p=np.load(d/'val_pred.npy',allow_pickle=False);assert p.shape==(len(full),70,35,4) and np.isfinite(p).all(),name
  p=p[mask];cols=[2,3] if lane=='warp' else list(map(int,r['blend'].split(',')))
  mix=blend(b,{'p':p},[('p',.15,cols)]);delta=score(mix,y)-score(b,y)
  assert abs(delta-float(r['delta']))<2e-6,(name,delta,r['delta'])
  audit.append(dict(name=name,lane=lane,fold=f,seed=r['seed'],delta_recomputed=delta,sha256=sha(d/'val_pred.npy')))
  return p
 audit=[];coverage=[];gpred={f:{} for f in refs};wp0={}
 for g,items in GROUPS.items():
  foldparts={1:[],2:[]}
  for lane,mode in items:
   ix=index(lane,mode);seeds=sorted({s for f,s in ix if f==1}&{s for f,s in ix if f==2});assert seeds,(lane,mode,'no matched seeds')
   for f in (1,2):foldparts[f].append(mean([obtain(lane,ix[f,s]) for s in seeds]))
   coverage.append(dict(group=g,lane=lane,mode=mode,seeds=','.join(map(str,seeds)),folds='1,2'))
   if lane=='warp':
    both=sorted(set(seeds)&{s for f,s in ix if f==0});assert both
    wp0[mode]=mean([obtain(lane,ix[0,s]) for s in both]);coverage.append(dict(group=g,lane=lane,mode=mode,seeds=','.join(map(str,both)),folds='0'))
  for f in (1,2):gpred[f][g]=mean(foldparts[f])
  print('GROUP READY',g,flush=True)
 gpred[0]['warp_uv']=mean(list(wp0.values()))
 # Use exactly the same available matched seeds across F1/F2; F0 only for WARP18.
 for f in (1,2):gpred[f]['wind_pool']=mean([gpred[f][g] for g in ('warp_uv','uv256','dual256','uv128_reserve')])
 recipes={}
 for w in (.05,.15,.30):
  tag=str(int(100*w))
  for g,cols in VARS.items():recipes[g+'_'+tag]=[(g,w,cols)]
  recipes['wind_pool_'+tag]=[('wind_pool',w,[2,3])]
  recipes['all_'+tag]=[('wind_pool',w,[2,3]),('rh',w,[0]),('thermo',w,[1])]
  recipes['all_no_warp_'+tag]=[('uv256',w/3,[2,3]),('dual256',w/3,[2,3]),('uv128_reserve',w/3,[2,3]),('rh',w,[0]),('thermo',w,[1])]
 rows=[];arrays={}
 for name,recipe in recipes.items():
  for f,(full,mask,b,y) in refs.items():
   if any(g not in gpred[f] for g,_,_ in recipe):continue
   p=blend(b,gpred[f],recipe);s=score(p,y);r=rmse(p,y);br=rmse(b,y);rows.append(dict(recipe=name,fold=f,score=s,base=score(b,y),delta=s-score(b,y),**{f'delta_rmse_{v}':float(x) for v,x in zip(('RH','T','U','V'),r-br)}))
 for f in (0,1,2):
  for g,p in gpred[f].items():arrays[f'{g}_f{f}']=p
 writecsv(out/'blend_scores.csv',rows);writecsv(out/'prediction_audit.csv',audit);writecsv(out/'coverage.csv',coverage)
 (out/'recipes.json').write_text(json.dumps(recipes,indent=2));np.savez_compressed(out/'group_predictions.npz',**arrays)
 # Small report, group predictions remain available locally for later analysis.
 with zipfile.ZipFile(out/'FUSION20_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
  for fn in ('blend_scores.csv','prediction_audit.csv','coverage.csv','recipes.json'):z.write(out/fn,fn)
 print('RESULTS (F1/F2 selection only; no independent confirmation)',flush=True)
 by={}
 for r in rows:by.setdefault(r['recipe'],{})[r['fold']]=r['delta']
 for n,v in sorted(by.items(),key=lambda z:min(z[1][1],z[1][2]),reverse=True):print(n, ' '.join(f'F{f}={x:+.6f}' for f,x in sorted(v.items())),flush=True)
 print('REPORT',out/'FUSION20_REPORT.zip',flush=True)
if __name__=='__main__':main()
