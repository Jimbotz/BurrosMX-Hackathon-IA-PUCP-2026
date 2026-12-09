"""CROSS78: causal cross-variable tendencies and terrain interaction. Historical-only pilot."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import numpy as np,pandas as pd,json,hashlib,argparse
from pathlib import Path
from datetime import datetime,timedelta
import temporal71_pilot as tm
from spatial73 import stats,score
N=tm.SCALE
RECIPES={'cross_uv':(2,3),'cross_rht':(0,1),'cross_all':(0,1,2,3),'cross_uv_t':(1,2,3)}
ALPHA=.25; RIDGE=.3

def features(X,t,s,tt):
 u,ok=tm.features(X,t,s,tt); r,ok2=tm.features(X[..., [2,3,0,1]],t,s,tt); assert np.array_equal(ok,ok2)
 z=np.concatenate([u/np.tile(N[2:],3),r/np.tile(N[:2],3)],axis=-1);dem=s['dem'].astype(float); dem=(dem-dem.mean())/dem.std(); return np.concatenate([z,z*dem[None,:,:,None]],axis=-1).astype(np.float32),u,ok

def fit(x,p,y,t,valid):
 out={}
 for h in range(3,24,3):
  k=valid&np.char.endswith(t,f'{h:02d}');a=x[k].reshape(-1,x.shape[-1]).astype(float);r=((y[k].astype(float)-p[k])/N).reshape(-1,4)
  sd=np.maximum(np.sqrt((a*a).mean(0)),1e-6);a/=sd; w=np.linalg.solve(a.T@a/len(a)+RIDGE*np.eye(a.shape[-1]),a.T@r/len(a));out[h]=(sd,w)
 return out

def predict(p,x,t,valid,model,variables):
 q=p.astype(float).copy()
 for h,(sd,w) in model.items():
  k=valid&np.char.endswith(t,f'{h:02d}');corr=(x[k]/sd)@w*N*ALPHA
  for v in variables:q[k,...,v]+=np.clip(corr[...,v],-N[v]*.1,N[v]*.1)
 if 0 in variables:q[valid,...,0]=np.clip(q[valid,...,0],0,100)
 assert np.array_equal(q[~valid],p[~valid]) and np.isfinite(q).all();return q

def main(a):
 a.out.mkdir(exist_ok=True,parents=True);m=json.loads(a.manifest.read_text());assert hashlib.sha256(a.oof.read_bytes()).hexdigest()==m['sha256']['init53_oof.npz']
 with np.load(a.train,allow_pickle=False) as z:X,Y,t=z['X'],z['Y'],z['times'].astype(str)
 with np.load(a.static,allow_pickle=False) as z:s=dict(z)
 hist=[];rows=[]
 with np.load(a.proxy,allow_pickle=False) as pr,np.load(a.oof,allow_pickle=False) as o:
  for f in tm.FOLDS:
   tt=pr[f't{f}'].astype(str);ix=np.searchsorted(t,tt);assert np.array_equal(t[ix],tt);y=Y[ix];b=pr[f'p{f}'];x,xt,ok=features(X,t,s,tt)
   if f in (6,2,1,0):
    assert np.array_equal(o[f't{f}'],tt);p=o[f'p{f}'];assert abs(score(p,y)-m['checks'][str(f)]['score_init53'])<2e-7
    ht,hx,hb,hy,hk,hxt=[np.concatenate([v[i] for v in hist]) for i in range(6)];cut=(datetime.strptime(tt[0],'%Y%m%d%H')-timedelta(hours=24)).strftime('%Y%m%d%H');k=ht<cut;model=fit(hx[k],hb[k],hy[k],ht[k],hk[k]);mt=tm.fit(hxt[k],hb[k],hy[k],ht[k],hk[k]);champ=tm.predict(p,xt,tt,ok,mt)
    for name,vs in RECIPES.items():
     q=predict(champ if name=='cross_rht' else p,x,tt,ok,model,vs);r=dict(recipe=name,fold=f,reference=m['checks'][str(f)]['reference'],score_base=score(champ,y),score_candidate=score(q,y),**stats(champ,q,y,tt));rows.append(r);print(r,flush=True)
   hist.append((tt,x,b,y,ok,xt))
 pd.DataFrame(rows).to_csv(a.out/'scores.csv',index=False);ranks={}
 for name in RECIPES:
  z={r['fold']:r for r in rows if r['recipe']==name};j=[z[f] for f in (1,0)];mean=float(np.mean([r['delta'] for r in j]));worst=min(r['delta'] for r in j);p10=min(r['p10'] for r in j);half=min(min(r['half_first'],r['half_last']) for r in j);may=min(z[f]['delta'] for f in (6,2));ranks[name]=dict(mean_recent=mean,worst_recent=worst,p10_min=p10,half_min=half,may_min=may,gate=bool(mean>=.0005 and worst>=.0002 and p10>0 and half>=-.0001 and may>=0))
 (a.out/'summary.json').write_text(json.dumps(ranks,indent=2));print(ranks,flush=True)
 if not a.test:return
 # Fixed export, no use of scores from Kaggle or test labels.
 ht,hx,hb,hy,hk,hxt=[np.concatenate([v[i] for v in hist]) for i in range(6)];model=fit(hx,hb,hy,ht,hk);mt=tm.fit(hxt,hb,hy,ht,hk)
 with np.load(a.test,allow_pickle=False) as z:X,t=z['X'],z['times'].astype(str)
 tt=t[np.array([int(v[-2:])%3==0 for v in t])];x,xt,ok=features(X,t,s,tt)
 ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in tt for i in range(70) for j in range(35)])
 cols=['RH','T','U','V'];p=pd.read_csv(a.champion);sample=pd.read_csv(a.sample);prev=pd.read_csv(a.temporal)
 assert all(list(d)==['id']+cols and np.array_equal(d.id,ids) for d in (p,sample,prev));p=p[cols].to_numpy().reshape(-1,70,35,4);prev=prev[cols].to_numpy().reshape(p.shape)
 ref=tm.predict(p,xt,tt,ok,mt);assert np.max(np.abs(ref-prev))<6e-9,'TEMPORAL25 parity failed'
 def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
 meta={'status':'EXPLORATORY_ONLY','limitations':'Reused June folds, mixed May proxies. UV_T selected post hoc after component diagnostics; not independently validated. Neither candidate passed original gate unless explicitly indicated. No test labels.','inputs':{k:sha(getattr(a,k)) for k in ('train','static','proxy','oof','manifest','test','champion','sample','temporal')},'fit_hours':len(ht),'fit_last':str(max(ht)),'ridge':RIDGE,'alpha':ALPHA,'models':{str(h):[sd.tolist(),w.tolist()] for h,(sd,w) in model.items()},'ranks':ranks,'files':{}}
 for name in ('cross_uv','cross_uv_t'):
  q=predict(p,x,tt,ok,model,RECIPES[name]);assert np.array_equal(q[...,0],p[...,0]) and np.array_equal(q[~ok],p[~ok]);df=pd.DataFrame(q.reshape(-1,4),columns=cols);df.insert(0,'id',ids);path=a.out/f'submission_{name}_exploratory.csv';df.to_csv(path,index=False,float_format='%.8f',lineterminator='\r\n');r=pd.read_csv(path);assert len(r)==646800 and np.array_equal(r.id,ids) and np.isfinite(r[cols]).all().all() and r.RH.between(0,100).all();meta['files'][path.name]={'sha256':sha(path),'rows':len(r),'rms_vs_temporal25':np.sqrt(np.mean((q-prev)**2,axis=(0,1,2))).tolist()}
 (a.out/'export_manifest.json').write_text(json.dumps(meta,indent=2));print(meta['files'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for k in ('train','static','proxy','oof','manifest','out'):ap.add_argument('--'+k,type=Path,required=True)
 for k in ('test','champion','sample','temporal'):ap.add_argument('--'+k,type=Path)
 main(ap.parse_args())
