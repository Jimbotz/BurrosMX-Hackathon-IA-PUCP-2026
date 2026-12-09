"""SPATIAL73: historical spatial calibration only, no test access."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.ndimage import gaussian_filter
NORM=np.array([25.360,2.0652,2.6776,2.0876]); RECIPES=('scale','shift','joint','joint_high_disagreement'); RIDGE=.3; ALPHA=.5

def score(p,y):return 1-np.mean(np.sqrt(np.mean((p.astype(float)-y)**2,axis=(0,1,2)))/NORM)
def stats(p,q,y,t):
 day=np.array([x[:8] for x in t]);days=np.unique(day);a=[];b=[];n=[]
 for d in days:
  k=day==d;a.append(np.sum((p[k].astype(float)-y[k])**2,axis=(0,1,2)));b.append(np.sum((q[k].astype(float)-y[k])**2,axis=(0,1,2)));n.append(k.sum()*p.shape[1]*p.shape[2])
 a,b,n=map(np.array,(a,b,n))
 def delta(i):return (np.sqrt(a[i].sum(axis=-2)/n[i].sum(axis=-1)[...,None])-np.sqrt(b[i].sum(axis=-2)/n[i].sum(axis=-1)[...,None]))/NORM/4
 dates=pd.to_datetime(days,format='%Y%m%d').to_numpy();starts=np.flatnonzero(dates[2:]-dates[:-2]==np.timedelta64(2,'D'));rng=np.random.default_rng(73);ix=(rng.choice(starts,(2000,int(np.ceil(len(days)/3))))[...,None]+np.arange(3)).reshape(2000,-1)[:,:len(days)]
 d=delta(np.arange(len(days)));h=[float(delta(i).sum()) for i in np.array_split(np.arange(len(days)),2)];return dict(delta=float(d.sum()),p10=float(np.quantile(delta(ix).sum(-1),.1)),half_first=h[0],half_last=h[1],**dict(zip(('delta_RH','delta_T','delta_U','delta_V'),map(float,d))))
def features(x,dem,gate,mode):
 a=gaussian_filter(x,(0,1,1),mode='nearest');b=gaussian_filter(x,(0,3,3),mode='nearest');c=gaussian_filter(x,(0,7,7),mode='nearest');gy,gx=np.gradient(a,axis=(1,2));s=[x-a,a-b,b-c];grad=[gy,gx]
 f=s if mode=='scale' else grad if mode=='shift' else s+grad+[s[0]*dem,s[1]*dem]
 if mode=='joint_high_disagreement':f=[a*gate for a in f]
 return np.stack(f,axis=-1)
def main(a):
 a.out.mkdir(parents=True,exist_ok=True);m=json.loads(a.manifest.read_text())
 for path in (a.oof,a.members):assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256'][path.name]
 with np.load(a.train,allow_pickle=False) as z:Y,t=z['Y'],z['times'].astype(str)
 with np.load(a.static,allow_pickle=False) as z:dem=z['dem'];dem=(dem-dem.mean())/dem.std()
 data={}
 with np.load(a.oof,allow_pickle=False) as o,np.load(a.members,allow_pickle=False) as mem:
  for f in (6,2,1,0):
   tt=o[f't{f}'];ix=np.searchsorted(t,tt);assert np.array_equal(t[ix],tt) and np.array_equal(mem[f't{f}'],tt);p=o[f'p{f}'];y=Y[ix];assert abs(score(p,y)-m['checks'][str(f)]['score_init53'])<2e-7;d=np.std(np.stack([mem[f'{k}{f}'] for k in ('h','oro','flat','local')]),axis=0);data[f]=(tt,p,y,d)
 rows=[];models={}
 for f in (2,1,0):
  tt,p,y,d=data[f];cut='2024051500' if f==2 else '2024053100';fs=(6,) if f==2 else (6,2);tt0,p0,y0,d0=[np.concatenate([data[k][j] for k in fs]) for j in range(4)];k0=(tt0<cut)&(np.char.endswith(tt0,'00')==False);k=~np.char.endswith(tt,'00');models[str(f)]={}
  for recipe in RECIPES:
   q=p.copy();models[str(f)][recipe]={}
   for v in range(4):
    scale=max(float(np.median(d0[k0,...,v])),1e-6);g0=np.clip(d0[k0,...,v]/scale-1,0,2)/2;g=np.clip(d[k,...,v]/scale-1,0,2)/2;A=features(p0[k0,...,v]/NORM[v],dem,g0,recipe);E=features(p[k,...,v]/NORM[v],dem,g,recipe);target=((y0[k0,...,v]-p0[k0,...,v])/NORM[v]).reshape(-1);A=A.reshape(-1,A.shape[-1]).astype(float);E=E.reshape(-1,E.shape[-1]).astype(float);sd=np.maximum(np.sqrt((A*A).mean(0)),1e-6);A/=sd;E/=sd;w=np.linalg.solve(A.T@A/len(A)+RIDGE*np.eye(A.shape[1]),A.T@target/len(A));corr=(E@w).reshape(p[k,...,v].shape)*NORM[v]*ALPHA;q[k,...,v]+=np.clip(corr,-NORM[v]*.1,NORM[v]*.1);models[str(f)][recipe][str(v)]={'coef':(w/sd).tolist(),'scale':scale}
   q[k,...,0]=np.clip(q[k,...,0],0,100);assert np.array_equal(q[~k],p[~k]) and np.isfinite(q).all();r=dict(fold=f,recipe=recipe,score_base=score(p,y),score_candidate=score(q,y),**stats(p,q,y,tt));rows.append(r);print(r,flush=True)
 ranks=[]
 for recipe in RECIPES:
  z={r['fold']:r for r in rows if r['recipe']==recipe};j=[z[f] for f in (1,0)];mean=float(np.mean([r['delta'] for r in j]));worst=min(r['delta'] for r in j);p10=min(r['p10'] for r in j);half=min(min(r['half_first'],r['half_last']) for r in j);may=z[2]['delta'];ranks.append(dict(recipe=recipe,mean_recent=mean,worst_recent=worst,p10_min=p10,half_min=half,may_F2=may,partial_gate=bool(mean>=.0005 and worst>=.0002 and p10>0 and half>=-.0001 and may>=0),promotion=False))
 pd.DataFrame(rows).to_csv(a.out/'spatial_scores.csv',index=False);(a.out/'spatial_summary.json').write_text(json.dumps(dict(ranks=ranks,models=models,alpha=ALPHA,ridge=RIDGE,limitations='May mixed proxies; same frozen May fit in both June folds; F6 not assessable. No independent holdout or test access; no promotion.'),indent=2));print(ranks,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('train','static','oof','members','manifest','out'):p.add_argument('--'+k,type=Path,required=True)
 main(p.parse_args())
