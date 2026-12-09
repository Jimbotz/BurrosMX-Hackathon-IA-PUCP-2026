"""Fixed pilot: causal GFS wind tendencies as an OOF residual correction. No test data or submissions."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import argparse,json
from pathlib import Path
from datetime import datetime,timedelta
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
SCALE=np.array([25.360,2.0652,2.6776,2.0876]); FOLDS=(3,4,5,6,2,1,0); RIDGE=.30; ALPHA=.25

def score(p,y): return 1-np.mean(np.sqrt(np.mean((p.astype('float64')-y)**2,axis=(0,1,2)))/SCALE)
def dates(t): return np.asarray([np.datetime64(datetime.strptime(v,'%Y%m%d%H'),'h') for v in t])
def features(X,t,s,tt):
    dt=dates(t); q=dates(tt); ix=np.searchsorted(dt,q); assert np.array_equal(dt[ix],q)
    ip=np.searchsorted(dt,q-np.timedelta64(1,'h')); im=np.searchsorted(dt,q-np.timedelta64(3,'h')); ok=(ip<len(dt))&(im<len(dt)); ip=np.minimum(ip,len(dt)-1); im=np.minimum(im,len(dt)-1); ok&=(dt[ip]==q-np.timedelta64(1,'h'))&(dt[im]==q-np.timedelta64(3,'h'))&np.array([v[-2:]!='00' for v in tt]);
    # No crossing daily initialization, no gaps, no use of future inputs.
    ok&=np.array([str(a)[:10]==str(b)[:10] for a,b in zip(q,dt[im])]);
    a=X[ix,...,2:].astype('float64'); b=X[ip,...,2:].astype('float64'); c=X[im,...,2:].astype('float64'); d=np.concatenate([a-b,(a-c)/3,(a-b)-(b-c)/2],axis=-1);d[~ok]=0
    pts=np.stack(np.meshgrid(s['wrf_lats'],s['wrf_lons'],indexing='ij'),-1); v=RegularGridInterpolator((s['gfs_lats'],s['gfs_lons']),d.transpose(1,2,0,3),bounds_error=True)(pts).transpose(2,0,1,3)
    return v,ok

def fit(x,p,y,t,valid):
    fits={}
    for h in (3,6,9,12,15,18,21):
        k=valid&np.array([int(v[-2:])==h for v in t]); assert k.sum()>=5
        a=x[k].reshape(-1,6); r=(y[k,...,2:].astype('float64')-p[k,...,2:]).reshape(-1,2); sd=np.maximum(np.sqrt(np.mean(a*a,axis=0)),1e-6); a=a/sd; coef=np.linalg.solve(a.T@a/len(a)+RIDGE*np.eye(6),a.T@r/len(a)); fits[h]=(sd,coef)
    return fits

def predict(b,x,t,valid,fits):
    q=b.astype('float64').copy()
    for h,(sd,c) in fits.items():
        k=valid&np.array([int(v[-2:])==h for v in t]); q[k,...,2:]+=ALPHA*((x[k]/sd)@c)
    assert np.array_equal(q[~valid],b[~valid]) and np.array_equal(q[...,:2],b[...,:2]) and np.isfinite(q).all();return q

def stats(b,q,y,t):
    # Resample consecutive blocks of 3 observed days; never bridge a missing day.
    day=np.array([v[:8] for v in t]); ds=np.unique(day); dts=np.array([np.datetime64(datetime.strptime(v,'%Y%m%d'),'D') for v in ds]); n=np.array([(day==d).sum() for d in ds]);
    es=[]
    for p in (b,q): es.append(np.array([np.sum((p[day==d].astype('float64')-y[day==d])**2,axis=(0,1,2)) for d in ds]))
    def delta(a,c,n):return np.sum((np.sqrt(a/n[...,None]/2450)-np.sqrt(c/n[...,None]/2450))/SCALE/4,axis=-1)
    blocks=np.array([np.arange(i,i+3) for i in range(len(ds)-2) if dts[i+2]-dts[i]==np.timedelta64(2,'D')]); rng=np.random.default_rng(71); idx=blocks[rng.integers(len(blocks),size=(2000,(len(ds)+2)//3))].reshape(2000,-1)[:,:len(ds)]; boot=delta(es[0][idx].sum(1),es[1][idx].sum(1),n[idx].sum(1)); halves=[float(delta(es[0][i].sum(0),es[1][i].sum(0),n[i].sum())) for i in np.array_split(np.arange(len(ds)),2)]; rm=np.sqrt(np.mean((b.astype('float64')-y)**2,axis=(0,1,2))); rc=np.sqrt(np.mean((q-y)**2,axis=(0,1,2)));return dict(score_base=score(b,y),score_candidate=score(q,y),delta=float(np.sum((rm-rc)/SCALE/4)),p10=float(np.quantile(boot,.1)),half_first=halves[0],half_last=halves[1],delta_U=float((rm[2]-rc[2])/SCALE[2]/4),delta_V=float((rm[3]-rc[3])/SCALE[3]/4))

def main():
    ap=argparse.ArgumentParser(); [ap.add_argument('--'+k,type=Path,required=True) for k in ('train','static','proxy','fusion','out')]; a=ap.parse_args(); z=np.load(a.train,allow_pickle=False);X,Y,t=z['X'],z['Y'],z['times'].astype(str);s=dict(np.load(a.static,allow_pickle=False));pr=np.load(a.proxy,allow_pickle=False);fr=np.load(a.fusion,allow_pickle=False);rows=[];diags=[]; hist=[]
    for f in FOLDS:
        tt=pr[f't{f}'].astype(str);ix=np.searchsorted(t,tt);assert np.array_equal(t[ix],tt);y=Y[ix];b=pr[f'p{f}']; x,ok=features(X,t,s,tt); assert b.shape==y.shape and np.isfinite(b).all();
        refs=[('proxy',b)];
        if f in (1,0): assert np.array_equal(fr[f't{f}'],tt);refs.append(('FUSION12',fr[f'p{f}']))
        for ref,p in refs:
            for h in (0,3,6,9,12,15,18,21):
                k=np.array([int(v[-2:])==h for v in tt]); e=(p[k].astype('float64')-y[k]); rm=np.sqrt(np.mean(e**2,axis=(0,1,2)));diags.append(dict(fold=f,reference=ref,hour=h,n=int(k.sum()),**dict(zip(('RH','T','U','V'),rm))))
        if hist:
            ht,hx,hb,hy,hk=[np.concatenate([v[i] for v in hist]) for i in range(5)];cut=(datetime.strptime(tt[0],'%Y%m%d%H')-timedelta(hours=24)).strftime('%Y%m%d%H'); k=ht<cut; fits=fit(hx[k],hb[k],hy[k],ht[k],hk[k]);
            for ref,p in refs:
                q=predict(p,x,tt,ok,fits);row=dict(fold=f,reference=ref,fit_hours=int(k.sum()),corrected_hours=int(ok.sum()),**stats(p,q,y,tt));rows.append(row); print(row,flush=True)
        hist.append((tt,x,b,y,ok))
    a.out.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(a.out/'pilot.csv',index=False);pd.DataFrame(diags).to_csv(a.out/'hourly.csv',index=False)
    j=[r for r in rows if r['reference']=='FUSION12'];m=[r for r in rows if r['reference']=='proxy' and r['fold'] in (6,2)];mean=float(np.mean([r['delta'] for r in j])); worst=min(r['delta'] for r in j); p10=min(r['p10'] for r in j);half=min(min(r['half_first'],r['half_last']) for r in j);may=min(r['delta'] for r in m); out=dict(mean_recent=mean,worst_recent=worst,p10_min=p10,half_min=half,may_min=may,gate_pass=bool(mean>=.0005 and worst>=.0002 and p10>0 and half>=-.0001 and may>=0),ridge=RIDGE,alpha=ALPHA,limitations='Proxy fit transferred to historical FUSION12, not INIT53; same reused folds; no test access. Bootstrap observed consecutive 3-day blocks.');(a.out/'summary.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__': main()
