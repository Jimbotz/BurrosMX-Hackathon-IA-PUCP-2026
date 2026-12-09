"""FREQUENCY47: supervised DCT ridge for spatial wind details. Historical fit only.
Fixed 6x6 GFS modes, diurnal interactions, ridge, 2-cell high-pass correction.
No AWS calls or GPU. May proxies and exact June FUSION41; full only on gate.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='4'
import argparse, json, sys, zipfile
from pathlib import Path
from datetime import datetime,timedelta
import numpy as np
import pandas as pd
from scipy.fft import dctn,idctn
from scipy.linalg import solve
import regime45_cpu as r45
require=r45.require
MODES=6; RIDGE=0.30; SIGMA=2.; ALPHAS=(.05,.10); FOLDS=(6,2,1,0)

def hours(t):return np.array([int(str(v)[-2:]) for v in t])
def cutoff(t):return (datetime.strptime(str(t),'%Y%m%d%H')-timedelta(hours=24)).strftime('%Y%m%d%H')
def features(x,t):
    x=np.asarray(x,dtype=np.float64);require(x.ndim==4 and x.shape[-1]==4 and len(x)==len(t),'GFS shape')
    z=dctn(x,axes=(1,2),norm='ortho')[:,:MODES,:MODES,:].reshape(len(x),-1)
    h=hours(t)*2*np.pi/24
    return z,np.column_stack([np.sin(h),np.cos(h),np.sin(2*h),np.cos(2*h)])
def fit(X,Y,t,cut):
    ix=np.flatnonzero(t<cut);require(len(ix)>30 and np.all(t[ix]<cut),'training cutoff')
    z,h=features(X[ix],t[ix]);mu=z.mean(0);sd=np.maximum(z.std(0),1e-6);z=(z-mu)/sd
    A=design(z,h); target=dctn(Y[ix,...,2:].astype(float),axes=(1,2),norm='ortho').reshape(len(ix),-1)
    mean=target.mean(0);G=A.T@A;G.flat[::len(G)+1]+=RIDGE*len(ix);C=solve(G,A.T@(target-mean),assume_a='pos');
    require(np.isfinite(C).all(),'nonfinite fit')
    return dict(mu=mu,sd=sd,coef=C,mean=mean,shape=np.asarray(Y.shape[1:3]),cutoff=cut,train_rows=len(ix),train_last=str(t[ix][-1]))
def design(z,h):
    return np.column_stack([z,h,*[.5*z*h[:,i,None] for i in range(h.shape[1])]])
def predict(model,x,t):
    z,h=features(x,t);A=design((z-model['mu'])/model['sd'],h);p=(A@model['coef']+model['mean']).reshape(len(x),*model['shape'],2)
    return p

def highpass(d):
    ny,nx=d.shape[1:3];ky=np.pi*np.arange(ny)/ny;kx=np.pi*np.arange(nx)/nx
    H=1-np.exp(-.5*SIGMA**2*(ky[:,None]**2+kx[None,:]**2));return d*H[None,:,:,None]
def blend(b,p,alpha,t):
    d=highpass(p-dctn(b[...,2:],axes=(1,2),norm='ortho'));q=b.copy();cor=idctn(d,axes=(1,2),norm='ortho');cor[hours(t)==0]=0;q[...,2:]+=alpha*cor
    require(np.array_equal(q[...,:2],b[...,:2]) and np.isfinite(q).all(),'blend contract');return q

def selftest():
    rng=np.random.default_rng(47);t=np.array([f'202405{1+i//24:02d}{i%24:02d}' for i in range(96)]);X=rng.normal(size=(96,7,6,4));Y=rng.normal(size=(96,9,7,4));cut=t[72];m=fit(X,Y,t,cut);p=predict(m,X[-24:],t[-24:]);Y[72:]+=1000;m2=fit(X,Y,t,cut);require(np.array_equal(m['coef'],m2['coef']),'future labels');q=blend(Y[-24:],p,.1,t[-24:]);require(np.array_equal(q[0],Y[-24]) and np.array_equal(q[...,:2],Y[-24:,...,:2]),'unchanged 00 and RH/T');require(np.max(np.abs(highpass(dctn(np.ones((2,9,7,2)),axes=(1,2),norm='ortho'))))<1e-12,'DC removal');require(np.allclose((q-Y[-24:])[...,2:].mean((1,2)),0,atol=1e-12),'zero spatial mean');print('SELFTEST OK: DCT, temporal cutoff, unchanged RH/T and 00 UTC, zero DC')

def main(a):
    root=a.ml.resolve();data=root/'data';out=root/'FREQUENCY47_audit';out.mkdir(exist_ok=True)
    for h in (root/'final26',root/'night38',root/'night39'):sys.path.insert(0,str(h))
    import reference39,train38,train39,run38,run39,collect39,fusion41_cpu as f41,audit33_cpu as audit
    require(r45.sha(a.champion)==r45.CHAMP,'FUSION41 CSV hash');train39.verify(data,'train.npz');train39.verify(data,'static.npz')
    with np.load(data/'train.npz',allow_pickle=False) as z:t=z['times'].astype(str);X=z['X'];Y=z['Y']
    require(np.all(t[:-1]<t[1:]),'train order');lookup={v:i for i,v in enumerate(t)}
    dirs={n:Path(json.loads((root/f'night{n}'/'latest_launch.json').read_text())['run_dir']) for n in (38,39)}
    def get(n,name,f,tt):
        tr,ru=(train38,run38) if n==38 else (train39,run39);lane=tr.CONFIGS[name]['lane'];d=(dirs[n]/'local' if lane=='local' else dirs[n]/'cloud'/lane)/f'{name}_{f}';require(ru.valid(d,name,str(f)),'invalid '+str(d));m=json.loads((d/'manifest.json').read_text());require(m['cutoff']==tr.cutoff(tr.FOLDS[int(f)][0]) and m['train_last']<m['cutoff'],'temporal provenance');return collect39.compact(d,f,tt)
    refs=reference39.reconstruct(root,a.aws);rows=[];fits={}
    for f in FOLDS:
        tt,h,y,tag=refs[f];o=(get(39,'oro192_ridge',f,tt)+get(39,'oro192_ridge_rep1',f,tt))/2;fl=(get(39,'flat192_long',f,tt)+get(39,'flat192_long_rep1',f,tt))/2;l=get(38,'local_seed',f,tt);b=f41.blend(h,o,fl,l,f41.RECIPES['split_local']);require(abs(audit.score(b,y)-audit.score(h,y)-r45.EXPECTED[f])<2e-7,'FUSION41 reconstruction');ix=[lookup[k] for k in tt];require(np.array_equal(Y[ix],y),'WRF alignment');m=fit(X,Y,t,cutoff(tt[0]));p=predict(m,X[ix],tt);fits[str(f)]={k:m[k] for k in ('cutoff','train_rows','train_last')}
        for alpha in ALPHAS:
            q=blend(b,p,alpha,tt);d=float(audit.score(q,y)-audit.score(b,y));ci=audit.block_bootstrap(b,q,y,tt);ss,n=audit.a.daily_ss(b,y,tt);qs,_=audit.a.daily_ss(q,y,tt);halves=[float(audit.a.delta_from_ss(ss[ix],qs[ix],n[ix],list(range(4)))) for ix in np.array_split(np.arange(len(n)),2)];per=audit.change(b,q,y);row=dict(fold=f,alpha=alpha,reference='FUSION41_exact_June' if f in (0,1) else 'FUSION41_May_wind_proxy',delta=d,p10=ci[0],half_first=halves[0],half_last=halves[1],delta_U=float(per[2]),delta_V=float(per[3]),smooth_control_delta=float(audit.score(blend(b,np.zeros_like(p),alpha,tt),y)-audit.score(b,y)));rows.append(row);print('FREQUENCY47',json.dumps(row),flush=True)
    ranks=[]
    for alpha in ALPHAS:
        z={r['fold']:r for r in rows if r['alpha']==alpha};j=[z[f] for f in (1,0)];mean=float(np.mean([r['delta'] for r in j]));worst=min(r['delta'] for r in j);p10=min(r['p10'] for r in j);half=min(min(r['half_first'],r['half_last']) for r in j);may=min(z[f]['delta'] for f in (6,2));ok=mean>=.0005 and worst>=.0002 and p10>0 and half>=-.0001 and may>=0;ranks.append(dict(alpha=alpha,mean_recent=mean,worst_recent=worst,p10_min=p10,half_min=half,may_min=may,eligible=bool(ok)))
    ranks.sort(key=lambda r:(r['eligible'],r['mean_recent']),reverse=True);best=next((r for r in ranks if r['eligible']),None);manifest=dict(selected=best,gate=r45.GATE,fit=fits,modes=MODES,ridge=RIDGE,sigma=SIGMA,limitations='Fixed spectral ridge, all-hour historical labels only, 24h embargo, May proxies, reused folds, no independent holdout. No test fitting or upload. RH/T and 00 UTC unchanged.')
    def report():
        pd.DataFrame(rows).to_csv(out/'scores.csv',index=False);(out/'rankings.json').write_text(json.dumps(ranks,indent=2));(out/'manifest.json').write_text(json.dumps(manifest,indent=2));
        with zipfile.ZipFile(out/'FREQUENCY47_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
            for k in ('scores.csv','rankings.json','manifest.json'):z.write(out/k,k)
    report();print('FREQUENCY47 RESULT',json.dumps(ranks),flush=True)
    if best and not a.cv_only:
        train39.verify(data,'test.npz');train39.verify(data,'sample_submission.csv');df=pd.read_csv(a.champion,dtype={'id':str});sm=pd.read_csv(data/'sample_submission.csv',dtype={'id':str});require(list(df)==['id','RH','T','U','V'] and np.array_equal(df.id,sm.id),'IDs');tt=np.unique(df.id.str.slice(0,10));ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in tt for i in range(70) for j in range(35)]);require(len(ids)==646800 and np.array_equal(ids,df.id.to_numpy()),'ID order');m=fit(X,Y,t,cutoff(tt[0]));
        with np.load(data/'test.npz',allow_pickle=False) as z:ts=z['times'].astype(str);xx=z['X'];ix=np.searchsorted(ts,tt);require(np.all(ix<len(ts)) and np.array_equal(ts[ix],tt),'test times');p=predict(m,xx[ix],tt)
        b=df[['RH','T','U','V']].to_numpy().reshape(len(tt),70,35,4);q=blend(b,p,best['alpha'],tt);df[['U','V']]=q[...,2:].reshape(-1,2);dst=out/'submission_frequency47.csv';tmp=dst.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');ck=pd.read_csv(tmp,dtype={'id':str});require(np.array_equal(ck.id,sm.id) and np.max(np.abs(ck[['RH','T','U','V']].to_numpy()-q.reshape(-1,4)))<1e-7,'CSV');tmp.replace(dst);np.savez_compressed(out/'frequency47_full_model.npz',**m);manifest.update(file=dst.name,sha256=r45.sha(dst),full_model_sha256=r45.sha(out/'frequency47_full_model.npz'));report()
    elif not best:print('NO CANDIDATE PASSED. KEEP FUSION41.',flush=True)
    print('REPORT',out/'FREQUENCY47_REPORT.zip',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ml',type=Path);p.add_argument('--aws',type=Path);p.add_argument('--champion',type=Path);p.add_argument('--cv-only',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest() if a.selftest else main(a)
