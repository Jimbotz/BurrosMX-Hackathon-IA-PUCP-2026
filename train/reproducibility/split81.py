"""Historical forward-only exploratory comparison. No public scores or test labels used."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import numpy as np,pandas as pd,json,hashlib,argparse
from pathlib import Path
from datetime import datetime,timedelta
from scipy.ndimage import gaussian_filter
import cross78 as cross
import temporal71_pilot as tm
from spatial73 import score,stats
N=tm.SCALE
H=range(3,24,3)
RECIPES={'split81_t':('spectral',.25),'split81_tu':('spectral',.25)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def extra(x,mode):
 if mode=='linear':return x
 z=x[...,:12]
 if mode=='nonlinear':
  d=z[...,[0,1,6,7]];inter=np.stack([d[...,i]*d[...,j] for i in range(4) for j in range(i+1,4)],-1)
  return np.concatenate([x,np.sign(z)*np.sqrt(np.abs(z)),z*np.abs(z),inter],-1).astype(np.float32)
 if mode=='spectral':
  low=gaussian_filter(z,(0,3,3,0),mode='nearest');gy,gx=np.gradient(low,axis=(1,2))
  return np.concatenate([x,z-low,gy,gx],-1).astype(np.float32)
 raise ValueError(mode)
def summaries(x,y,p,t,ok):
 ans=[]
 for i in np.flatnonzero(ok):
  a=x[i].reshape(-1,x.shape[-1]).astype(float);r=((y[i].astype(float)-p[i])/N).reshape(-1,4)
  ans.append((t[i],int(t[i][-2:]),len(a),a.T@a,a.T@r))
 return ans
def fit(hist,cut):
 out={}
 for h in H:
  sel=[v for v in hist if v[0]<cut and v[1]==h];n=sum(v[2] for v in sel);assert n>0
  G=sum(v[3] for v in sel)/n;R=sum(v[4] for v in sel)/n;sd=np.maximum(np.sqrt(np.diag(G)),1e-6)
  w=np.linalg.solve(G/sd[:,None]/sd[None,:]+.3*np.eye(len(sd)),R/sd[:,None]);out[h]=(sd,w)
 return out
def predict(p,x,t,ok,model,alpha):
 q=p.astype(float).copy()
 for h,(sd,w) in model.items():
  k=ok&np.char.endswith(t,f'{h:02d}');corr=(x[k]/sd)@w*N*alpha
  q[k,...,1:]+=np.clip(corr[...,1:],-N[1:]*.1,N[1:]*.1)
 assert np.array_equal(q[...,0],p[...,0]) and np.array_equal(q[~ok],p[~ok]) and np.isfinite(q).all()
 return q
def main(a):
 a.out.mkdir(exist_ok=True,parents=True);m=json.loads(a.manifest.read_text());assert sha(a.oof)==m['sha256']['init53_oof.npz']
 with np.load(a.train,allow_pickle=False) as z:X,Y,t=z['X'],z['Y'],z['times'].astype(str)
 with np.load(a.static,allow_pickle=False) as z:s=dict(z)
 hist={k:[] for k in ('linear','spectral')};rows=[];prev=pd.read_csv(a.cross_scores);old=prev[prev.recipe=='cross_uv_t'].set_index('fold')
 with np.load(a.proxy,allow_pickle=False) as pr,np.load(a.oof,allow_pickle=False) as o:
  for f in tm.FOLDS:
   tt=pr[f't{f}'].astype(str);ix=np.searchsorted(t,tt);assert np.array_equal(t[ix],tt);y=Y[ix];b=pr[f'p{f}'];x,_,ok=cross.features(X,t,s,tt)
   evaluate=f in (6,2,1,0)
   if evaluate:
    assert np.array_equal(o[f't{f}'],tt);p=o[f'p{f}'];assert abs(score(p,y)-m['checks'][str(f)]['score_init53'])<2e-7
    cut=(datetime.strptime(tt[0],'%Y%m%d%H')-timedelta(hours=24)).strftime('%Y%m%d%H');q0=predict(p,x,tt,ok,fit(hist['linear'],cut),.25)
    assert abs(score(q0,y)-old.loc[f,'score_candidate'])<2e-8,(f,score(q0,y),old.loc[f,'score_candidate'])
   for mode in hist:
    xx=extra(x,mode)
    if evaluate:
     model=fit(hist[mode],cut)
     for name,(mm,alpha) in RECIPES.items():
      if mm!=mode:continue
      sp=predict(p,xx,tt,ok,model,alpha);q=q0.copy();q[...,1]=sp[...,1]
      if name=='split81_tu':q[...,2]=predict(p,x,tt,ok,fit(hist['linear'],cut),.50)[...,2]
      r=dict(recipe=name,fold=f,reference=m['checks'][str(f)]['reference'],score_base=score(q0,y),score_candidate=score(q,y),**stats(q0,q,y,tt));rows.append(r);print(r,flush=True)
    hist[mode].extend(summaries(xx,y,b,tt,ok));del xx
   print('FOLD COMPLETE',f,flush=True)
 pd.DataFrame(rows).to_csv(a.out/'scores.csv',index=False)
 ranks={}
 for name in RECIPES:
  z={r['fold']:r for r in rows if r['recipe']==name};j=[z[f] for f in (1,0)];mean=float(np.mean([r['delta'] for r in j]));worst=min(r['delta'] for r in j);p10=min(r['p10'] for r in j);half=min(min(r['half_first'],r['half_last']) for r in j);may=min(z[f]['delta'] for f in (6,2));ranks[name]=dict(mean_recent=mean,worst_recent=worst,p10_min=p10,half_min=half,may_min=may,gate=bool(mean>=.0005 and worst>=.0002 and p10>0 and half>=-.0001 and may>=0))
 (a.out/'summary.json').write_text(json.dumps(ranks,indent=2));print(ranks,flush=True)
 if not a.test:return
 eligible=[n for n,r in ranks.items() if r['worst_recent']>0 and r['may_min']>=0 and r['half_min']>=-.0001];eligible=sorted(eligible,key=lambda n:ranks[n]['mean_recent'],reverse=True)[:2]
 if not eligible:return
 with np.load(a.test,allow_pickle=False) as z:X,t=z['X'],z['times'].astype(str)
 tt=t[np.array([int(v[-2:])%3==0 for v in t])];x,_,ok=cross.features(X,t,s,tt);ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in tt for i in range(70) for j in range(35)])
 cols=['RH','T','U','V'];p=pd.read_csv(a.init53);sample=pd.read_csv(a.sample);prev=pd.read_csv(a.champion);assert all(list(d)==['id']+cols and np.array_equal(d.id,ids) for d in (p,sample,prev));p=p[cols].to_numpy().reshape(-1,70,35,4);prev=prev[cols].to_numpy().reshape(p.shape)
 cut='9999999999';q0=predict(p,x,tt,ok,fit(hist['linear'],cut),.25);assert np.max(np.abs(q0-prev))<1e-8,'CROSS78 parity failed'
 meta={'status':'EXPLORATORY_ONLY','limitations':'Repeated June validation, May mixed proxies, no independent holdout. No test labels or leaderboard-derived fit.','inputs':{k:sha(getattr(a,k)) for k in ('train','static','proxy','oof','manifest','cross_scores','test','init53','sample','champion')},'ranks':ranks,'files':{},'models':{},'selection':'Post hoc from campaign79 component diagnostics; not independent. T uses spectral25, U uses original linear25 or linear50, V uses original linear25.','linear_fit':{str(h):[sd.tolist(),w.tolist()] for h,(sd,w) in fit(hist['linear'],cut).items()}}
 for n in eligible:
  mode,alpha=RECIPES[n];model=fit(hist[mode],cut);sp=predict(p,extra(x,mode),tt,ok,model,alpha);q=q0.copy();q[...,1]=sp[...,1]
  if n=='split81_tu':q[...,2]=predict(p,x,tt,ok,fit(hist['linear'],cut),.50)[...,2]
  path=a.out/f'submission_{n}_exploratory.csv';df=pd.DataFrame(q.reshape(-1,4),columns=cols);df.insert(0,'id',ids);df.to_csv(path,index=False,float_format='%.8f',lineterminator='\r\n');r=pd.read_csv(path);assert len(r)==646800 and np.array_equal(r.id,ids) and np.isfinite(r[cols]).all().all() and r.RH.between(0,100).all();meta['files'][path.name]={'sha256':sha(path),'rows':len(r),'rms_vs_cross78':np.sqrt(np.mean((q-prev)**2,axis=(0,1,2))).tolist()};meta['models'][n]={'mode':mode,'alpha':alpha,'fit':{str(h):[sd.tolist(),w.tolist()] for h,(sd,w) in model.items()}}
 (a.out/'export_manifest.json').write_text(json.dumps(meta,indent=2));print(meta['files'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for k in ('train','static','proxy','oof','manifest','cross_scores','out'):ap.add_argument('--'+k.replace('_','-'),type=Path,required=True)
 for k in ('test','init53','sample','champion'):ap.add_argument('--'+k,type=Path)
 main(ap.parse_args())
