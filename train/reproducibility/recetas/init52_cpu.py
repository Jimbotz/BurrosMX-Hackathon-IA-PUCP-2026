"""INIT52: fixed interpolated physical prior + local ridge residual at 00 UTC.
Historical pilot and exact champion evaluation; no test access in audit.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import argparse, json, sys, zipfile, io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import init51_cpu as old
require=old.require

def physical(X,s):
    x=np.asarray(X,dtype=float).copy(); x[...,0]=x[...,0]/100*old.sat(x[...,1]); yy,xx=np.meshgrid(s['wrf_lats'],s['wrf_lons'],indexing='ij'); pts=np.stack((yy,xx),-1); return RegularGridInterpolator((s['gfs_lats'],s['gfs_lons']),x.transpose(1,2,0,3),bounds_error=True)(pts).transpose(2,0,1,3)

def fit(F,B,Y,t,tt,cut):
    i=np.flatnonzero(t<cut); j=np.searchsorted(t,tt);require(len(i)>=20 and np.all(j<len(t)) and np.array_equal(t[j],tt) and old.zero(t).all() and old.zero(tt).all(),'time alignment'); y=Y[i].astype(float); y[...,0]=y[...,0]/100*old.sat(y[...,1]); y=(y-B[i]).reshape(len(i),-1,4); p=B[j].reshape(len(j),-1,4).copy()
    for a in range(0,y.shape[1],64):
        b=min(a+64,y.shape[1]); A=F[i,a:b].transpose(1,0,2); E=F[j,a:b].transpose(1,0,2); mu=A.mean(1,keepdims=True); sd=np.maximum(A.std(1,keepdims=True),1e-7); A=(A-mu)/sd; E=(E-mu)/sd; v=y[:,a:b].transpose(1,0,2); m=v.mean(1,keepdims=True); AT=A.transpose(0,2,1); C=np.linalg.solve(AT@A+len(i)*old.RIDGE*np.eye(A.shape[-1]),AT@(v-m)); p[:,a:b]+=(E@C+m).transpose(1,0,2)
    p[...,0]=np.clip(100*p[...,0]/old.sat(p[...,1]),0,100); require(np.isfinite(p).all(),'finite');return p.reshape(len(j),*Y.shape[1:]),dict(cutoff=cut,train_days=len(i),train_last=str(t[i[-1]]))

def pilot(a):
    X,Y,t,s=old.load(a.train,a.static); k=old.zero(t); F=old.features(X[k],s); B=physical(X[k],s); rows=[]
    with zipfile.ZipFile(a.pilot) as z, np.load(io.BytesIO(z.read('proxy_oof.npz')),allow_pickle=False) as pr, np.load(io.BytesIO(z.read('fusion12_ref.npz')),allow_pickle=False) as fr:
        for f in (3,4,5,6,2,1,0):
            tt=pr[f't{f}'].astype(str); p,fi=fit(F,B,Y[k],t[k],tt[old.zero(tt)],old.cutoff(tt[0])); v=Y[np.searchsorted(t,tt)].astype(float); p0,_=old.fit(F,Y[k],t[k],tt[old.zero(tt)],old.cutoff(tt[0]));
            for tag,ref in [('proxy',pr)]+([('FUSION12',fr)] if f in (0,1) else []):
                b=ref[f'p{f}'].astype(float); require(np.array_equal(ref[f't{f}'].astype(str),tt),'pilot alignment'); d0=old.delta(b,old.blend(b,p0,tt),v)
                for recipe,w in WEIGHTS.items():
                    d=old.delta(b,blend(b,p,tt,w),v); r=dict(fold=f,reference=tag,recipe=recipe.replace('_frequency',''),delta=float(d.sum()),init51=float(d0.sum()),**dict(zip(('RH','T','U','V'),map(float,d)))); rows.append(r); print(r,flush=True)
    pd.DataFrame(rows).to_csv(a.pilot_out,index=False)

FOLDS=(6,2,1,0)
RECIPES=('init51_control','residual25_frequency','residual_mixed_frequency')
WEIGHTS={'residual25_frequency':(.25,.25,.25,.25),'residual_mixed_frequency':(.25,.50,.50,.50)}
EXPECTED51={6:.0005031171958997865,2:.00032661693363688683,1:.00046261548741758377,0:.00004982376667477143}
def blend(b,p,t,w):
    k=old.zero(t); q=b.copy(); w=np.asarray(w,dtype=float);require(p.shape==b[k].shape and w.shape==(4,),'blend shape');q[k]=(1-w)*b[k]+w*p;require(np.array_equal(q[~k],b[~k]) and np.isfinite(q).all(),'blend mask');return q

def main(a):
    root=a.ml.resolve();data=root/'data';out=root/'INIT52_audit';out.mkdir(exist_ok=True)
    for h in (root/'final26',root/'night38',root/'night39'):sys.path.insert(0,str(h))
    import reference39,train38,train39,run38,run39,collect39,fusion41_cpu as f41,audit33_cpu as audit,regime45_cpu as r45,frequency47_cpu as freq
    require(old.sha(a.champion)==r45.CHAMP,'FUSION41 CSV hash');train39.verify(data,'train.npz');train39.verify(data,'static.npz');X,Y,t,s=old.load(data/'train.npz',data/'static.npz');k=old.zero(t);F=old.features(X[k],s);B=physical(X[k],s)
    dirs={n:Path(json.loads((root/f'night{n}'/'latest_launch.json').read_text())['run_dir']) for n in (38,39)}
    def get(n,name,f,tt):
        tr,ru=(train38,run38) if n==38 else (train39,run39);lane=tr.CONFIGS[name]['lane'];d=(dirs[n]/'local' if lane=='local' else dirs[n]/'cloud'/lane)/f'{name}_{f}';require(ru.valid(d,name,str(f)),'invalid '+str(d));m=json.loads((d/'manifest.json').read_text());require(m['cutoff']==tr.cutoff(tr.FOLDS[int(f)][0]) and m['train_last']<m['cutoff'],'temporal provenance');return collect39.compact(d,f,tt)
    refs=reference39.reconstruct(root,a.aws);rows=[];fits={}
    freq_expected={6:.00029969938528107143,2:.0001564513021509173,1:.00009207766549590435,0:.00002032823993591837}
    for f in FOLDS:
        tt,h,y,tag=refs[f];tt=np.asarray(tt).astype(str);o=(get(39,'oro192_ridge',f,tt)+get(39,'oro192_ridge_rep1',f,tt))/2;fl=(get(39,'flat192_long',f,tt)+get(39,'flat192_long_rep1',f,tt))/2;l=get(38,'local_seed',f,tt);b=f41.blend(h,o,fl,l,f41.RECIPES['split_local']);require(abs(audit.score(b,y)-audit.score(h,y)-r45.EXPECTED[f])<2e-7,'FUSION41 reconstruction');ix=np.searchsorted(t,tt);require(np.array_equal(t[ix],tt) and np.array_equal(Y[ix],y),'WRF alignment');p,fi=fit(F,B,Y[k],t[k],tt[old.zero(tt)],old.cutoff(tt[0]));fits[str(f)]=fi
        m=freq.fit(X,Y,t,old.cutoff(tt[0]));spectral=freq.blend(b,freq.predict(m,X[ix],tt),.05,tt);require(abs(audit.score(spectral,y)-audit.score(b,y)-freq_expected[f])<2e-7,'FREQUENCY47 reconstruction')
        p0,_=old.fit(F,Y[k],t[k],tt[old.zero(tt)],old.cutoff(tt[0])); control=old.blend(spectral,p0,tt);require(abs(audit.score(control,y)-audit.score(b,y)-EXPECTED51[f])<2e-7,'INIT51 reproduction'); q0=blend(spectral,p,tt,WEIGHTS['residual25_frequency']);q1=blend(spectral,p,tt,WEIGHTS['residual_mixed_frequency'])
        for recipe,q in zip(RECIPES,(control,q0,q1)):
            d=audit.change(b,q,y);ci=audit.block_bootstrap(b,q,y,tt);ss,n=audit.a.daily_ss(b,y,tt);qs,_=audit.a.daily_ss(q,y,tt);halves=[float(audit.a.delta_from_ss(ss[j],qs[j],n[j],list(range(4)))) for j in np.array_split(np.arange(len(n)),2)];r=dict(fold=f,reference='FUSION41_exact_June' if f in (1,0) else 'May_mixed_proxy',recipe=recipe,delta=float(d.sum()),p10=ci[0],half_first=halves[0],half_last=halves[1],**{f'delta_{v}':float(d[i]) for i,v in enumerate(('RH','T','U','V'))});rows.append(r);print('INIT52',json.dumps(r),flush=True)
        # Oracle bound: completely removing all 00 UTC errors. Not an attainable prediction.
        oracle=b.copy();oracle[old.zero(tt)]=y[old.zero(tt)];fits[str(f)]['oracle_zero_upper_bound']=float(audit.score(oracle,y)-audit.score(b,y))
    ranks=[]
    for recipe in RECIPES:
        z={r['fold']:r for r in rows if r['recipe']==recipe};j=[z[f] for f in (1,0)];mean=float(np.mean([r['delta'] for r in j]));worst=min(r['delta'] for r in j);p10=min(r['p10'] for r in j);half=min(min(r['half_first'],r['half_last']) for r in j);may=min(z[f]['delta'] for f in (6,2));ok=mean>=.0005 and worst>=.0002 and p10>0 and half>=-.0001 and may>=0;ranks.append(dict(recipe=recipe,mean_recent=mean,worst_recent=worst,p10_min=p10,half_min=half,may_min=may,eligible=bool(ok)))
    ranks.sort(key=lambda r:(r['eligible'],r['mean_recent']),reverse=True);manifest=dict(selected=next((r for r in ranks if r['eligible']),None),gate=r45.GATE,fit=fits,weights={k:list(v) for k,v in WEIGHTS.items()},ridge=old.RIDGE,frequency_alpha=.05,source_sha256=old.sha(Path(__file__)),limitations='Fixed residual 00 UTC specialist with geographic interpolation prior; 25% all or 25% RH and 50% TUV, plus fixed spectral correction; historical INIT51 control reproduced; FUSION41 exact June, mixed May proxies; reused folds; no independent holdout; evaluation only; no test fitting or upload. Oracle bound diagnostic only.')
    pd.DataFrame(rows).to_csv(out/'scores.csv',index=False);(out/'rankings.json').write_text(json.dumps(ranks,indent=2));(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(out/'INIT52_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('scores.csv','rankings.json','manifest.json'):z.write(out/name,name)
    print('INIT52 RESULT',json.dumps(ranks),flush=True);print('REPORT',out/'INIT52_REPORT.zip',flush=True)

def selftest():
    rng=np.random.default_rng(52);t=np.array([f'202405{i:02d}00' for i in range(1,31)]);X=rng.normal(size=(30,5,4,4));X[...,0]+=60;X[...,1]+=280;Y=rng.normal(size=(30,7,6,4));Y[...,0]+=60;Y[...,1]+=280;s=dict(gfs_lats=np.linspace(2,0,5),gfs_lons=np.linspace(0,2,4),wrf_lats=np.linspace(.2,1.8,7),wrf_lons=np.linspace(.2,1.8,6));F=old.features(X,s);B=physical(X,s);require(B.shape==Y.shape,'physical grid');tt=t[26:];cut=old.cutoff(tt[0]);p,_=fit(F,B,Y,t,tt,cut);Y2=Y.copy();Y2[t>=cut]+=100;p2,_=fit(F,B,Y2,t,tt,cut);require(np.array_equal(p,p2),'future-label exclusion');b=np.repeat(Y[26:],2,axis=0);ts=np.array([str(v)[:8]+h for v in tt for h in ('00','03')]);q=blend(b,p,ts,WEIGHTS['residual_mixed_frequency']);require(np.array_equal(q[1::2],b[1::2]) and np.isfinite(q).all(),'hour mask');require(np.allclose(q[::2,...,0],.75*b[::2,...,0]+.25*p[...,0]) and np.allclose(q[::2,...,1:],.5*b[::2,...,1:]+.5*p[...,1:]),'fixed channel weights');print('SELFTEST OK: geographic prior, cutoff, future-label invariance, channel weights, unchanged nonzero hours')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ml',type=Path);p.add_argument('--aws',type=Path);p.add_argument('--champion',type=Path);p.add_argument('--selftest',action='store_true');p.add_argument('--pilot',type=Path);p.add_argument('--train',type=Path);p.add_argument('--static',type=Path);p.add_argument('--pilot-out',type=Path);a=p.parse_args();selftest() if a.selftest else pilot(a) if a.pilot else main(a)
