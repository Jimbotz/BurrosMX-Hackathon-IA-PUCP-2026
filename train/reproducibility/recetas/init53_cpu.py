"""INIT53: fixed lower-regularization 00 UTC local residual, evaluated against INIT52.
Historical only; no test inference, no GPU, no upload. Requires existing night39 scripts.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import argparse,json,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import init51_cpu as old
import init52_cpu as init
require=old.require
WEIGHTS=(.25,.75,.75,.75)
RIDGE=.03
EXPECTED={6:.0006544824416058676,2:.000447729783864006,1:.0006977904580469974,0:.00018319277168898248}
FREQ_EXPECTED={6:.00029969938528107143,2:.0001564513021509173,1:.00009207766549590435,0:.00002032823993591837}

def fit_new(F,B,Y,t,tt,cut):
    saved=old.RIDGE
    try:
        old.RIDGE=RIDGE
        return init.fit(F,B,Y,t,tt,cut)
    finally:
        old.RIDGE=saved

def main(a):
    root=a.ml.resolve();data=root/'data';out=root/'INIT53_audit';out.mkdir(exist_ok=True)
    for h in (root/'final26',root/'night38',root/'night39'):sys.path.insert(0,str(h))
    import reference39,train38,train39,run38,run39,collect39,fusion41_cpu as f41,audit33_cpu as audit,regime45_cpu as r45,frequency47_cpu as freq
    require(old.sha(a.champion)==r45.CHAMP,'FUSION41 CSV hash');train39.verify(data,'train.npz');train39.verify(data,'static.npz')
    require(old.RIDGE==.30 and init.WEIGHTS['residual_mixed_frequency']==(.25,.50,.50,.50),'INIT52 settings mismatch')
    X,Y,t,s=old.load(data/'train.npz',data/'static.npz');k=old.zero(t);F=old.features(X[k],s);B=init.physical(X[k],s)
    dirs={n:Path(json.loads((root/f'night{n}'/'latest_launch.json').read_text())['run_dir']) for n in (38,39)}
    def get(n,name,f,tt):
        tr,ru=(train38,run38) if n==38 else (train39,run39);lane=tr.CONFIGS[name]['lane'];d=(dirs[n]/'local' if lane=='local' else dirs[n]/'cloud'/lane)/f'{name}_{f}';require(ru.valid(d,name,str(f)),'invalid '+str(d));m=json.loads((d/'manifest.json').read_text());require(m['cutoff']==tr.cutoff(tr.FOLDS[int(f)][0]) and m['train_last']<m['cutoff'],'temporal provenance');return collect39.compact(d,f,tt)
    refs=reference39.reconstruct(root,a.aws);rows=[];fits={}
    for f in (6,2,1,0):
        tt,h,y,tag=refs[f];tt=np.asarray(tt).astype(str)
        o=(get(39,'oro192_ridge',f,tt)+get(39,'oro192_ridge_rep1',f,tt))/2;fl=(get(39,'flat192_long',f,tt)+get(39,'flat192_long_rep1',f,tt))/2;l=get(38,'local_seed',f,tt)
        b=f41.blend(h,o,fl,l,f41.RECIPES['split_local']);require(abs(audit.score(b,y)-audit.score(h,y)-r45.EXPECTED[f])<2e-7,'FUSION41 reconstruction')
        ix=np.searchsorted(t,tt);require(np.array_equal(t[ix],tt) and np.array_equal(Y[ix],y),'WRF alignment');cut=old.cutoff(tt[0]);tz=tt[old.zero(tt)]
        m=freq.fit(X,Y,t,cut);sp=freq.blend(b,freq.predict(m,X[ix],tt),.05,tt);require(abs(audit.score(sp,y)-audit.score(b,y)-FREQ_EXPECTED[f])<2e-7,'frequency reconstruction')
        p,fi=init.fit(F,B,Y[k],t[k],tz,cut);base=init.blend(sp,p,tt,init.WEIGHTS['residual_mixed_frequency']);require(abs(audit.score(base,y)-audit.score(b,y)-EXPECTED[f])<2e-7,'INIT52 reconstruction');print('INIT52 VERIFIED',f,audit.score(base,y),flush=True)
        g,fi2=fit_new(F,B,Y[k],t[k],tz,cut);require(fi==fi2,'training rows mismatch');fits[str(f)]=fi
        q=init.blend(sp,g,tt,WEIGHTS);require(np.array_equal(q[~old.zero(tt)],base[~old.zero(tt)]),'nonzero hours unchanged')
        d=audit.change(base,q,y);ci=audit.block_bootstrap(base,q,y,tt);ss,n=audit.a.daily_ss(base,y,tt);qs,_=audit.a.daily_ss(q,y,tt);halves=[float(audit.a.delta_from_ss(ss[j],qs[j],n[j],list(range(4)))) for j in np.array_split(np.arange(len(n)),2)]
        r=dict(fold=f,reference='INIT52_exact_June' if f in (1,0) else 'INIT52_mixed_May_proxy',delta=float(d.sum()),delta_vs_fusion41=float(audit.score(q,y)-audit.score(b,y)),p10=float(ci[0]),half_first=halves[0],half_last=halves[1],**{f'delta_{v}':float(d[i]) for i,v in enumerate(('RH','T','U','V'))});rows.append(r);print('INIT53',json.dumps(r),flush=True)
    z={r['fold']:r for r in rows};j=[z[f] for f in (1,0)];mean=float(np.mean([r['delta'] for r in j]));worst=min(r['delta'] for r in j);p10=min(r['p10'] for r in j);half=min(min(r['half_first'],r['half_last']) for r in j);may=min(z[f]['delta'] for f in (6,2));ok=mean>=.0005 and worst>=.0002 and p10>0 and half>=-.0001 and may>=0
    rank=dict(recipe='local_residual_ridge003',mean_recent=mean,worst_recent=worst,p10_min=p10,half_min=half,may_min=may,eligible=bool(ok));manifest=dict(selected=rank if ok else None,gate=r45.GATE,fit=fits,ridge=RIDGE,weights=list(WEIGHTS),source_sha256=old.sha(Path(__file__)),limitations='Pilot-informed fixed local ridge and weights. Reused folds; early historical proxies had negative deltas; May mixed proxies; exact June reconstruction. No independent holdout, evaluation only, no new test inference or submission. Compare incrementally against INIT52.')
    pd.DataFrame(rows).to_csv(out/'scores.csv',index=False);(out/'rankings.json').write_text(json.dumps([rank],indent=2));(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(out/'INIT53_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('scores.csv','rankings.json','manifest.json'):z.write(out/name,name)
    print('INIT53 RESULT',json.dumps(rank),flush=True);print('REPORT',out/'INIT53_REPORT.zip',flush=True)

def selftest():
    rng=np.random.default_rng(53);t=np.array([f'202405{i:02d}00' for i in range(1,31)]);X=rng.normal(size=(30,5,4,4));X[...,0]+=60;X[...,1]+=280;Y=rng.normal(size=(30,7,6,4));Y[...,0]+=60;Y[...,1]+=280;s=dict(gfs_lats=np.linspace(2,0,5),gfs_lons=np.linspace(0,2,4),wrf_lats=np.linspace(.2,1.8,7),wrf_lons=np.linspace(.2,1.8,6));F=old.features(X,s);B=init.physical(X,s);tt=t[26:];cut=old.cutoff(tt[0]);p,_=fit_new(F,B,Y,t,tt,cut);Y2=Y.copy();Y2[t>=cut]+=100;p2,_=fit_new(F,B,Y2,t,tt,cut);require(np.array_equal(p,p2) and old.RIDGE==.3,'label embargo and original ridge preserved');b=np.repeat(Y[26:],2,axis=0);ts=np.array([str(v)[:8]+h for v in tt for h in ('00','03')]);q=init.blend(b,p,ts,WEIGHTS);require(np.array_equal(q[1::2],b[1::2]) and np.isfinite(q).all(),'hour mask');print('SELFTEST OK: fixed ridge, cutoff, future label exclusion, unchanged nonzero hours')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ml',type=Path);p.add_argument('--aws',type=Path);p.add_argument('--champion',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest() if a.selftest else main(a)
