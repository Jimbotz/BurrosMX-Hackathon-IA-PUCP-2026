"""Export frozen INIT52 mixed recipe, NOT gate approved. Fit only historical train.npz.
Explicit opt-in required. No submission to Kaggle or AWS calls.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import argparse, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import init51_cpu as old
import init52_cpu as init
import frequency47_cpu as freq
require=old.require
sha=old.sha
HASH={
 'train':'f5120b7a7cf5661e8e4143a726f2d22d13905d11d878afb60c8ff5cd02444844',
 'static':'0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165',
 'test':'97894492e5caae72e45b09f0d4d8bd87e03c12e5029f33d276b353870aa5c0bd',
 'sample':'507d20c815b09f253b43696dc611312355672f1552d2b313e940b32f7f0ca6a7',
 'champion':'5bb7f4ee4102ed258cbd0a89d599d188b74cb14432bfbd078f46370c664fa0bd',
 'init52':'4d73205c0f9b63d56cf8c32f4ea1feaae1974e9b49743bfda1dba48d2233f9df',
 'init51':'2fba74af4bda4a9cff6a1ff7ff90bef357a30d522c49280bb5530210694a4ff3',
 'frequency47':'75aae94669e4a77d8f741d5ab52911da07c458d1cb99cb73f142b294cf8a9081'}
WEIGHTS=(.25,.5,.5,.5)
EXPECTED={6:.0006544824416058676,2:.000447729783864006,1:.0006977904580469974,0:.00018319277168898248}

def fit_local(F,B,Y,t,cut):
    i=np.flatnonzero(t<cut);require(len(i)>=20 and old.zero(t).all(),'training hours')
    y=Y[i].astype(float);y[...,0]=y[...,0]/100*old.sat(y[...,1]);y=(y-B[i]).reshape(len(i),-1,4)
    n,d=F.shape[1:]; mu=np.empty((n,1,d));sd=mu.copy();coef=np.empty((n,d,4));mean=np.empty((n,1,4))
    for a in range(0,n,64):
        b=min(a+64,n);A=F[i,a:b].transpose(1,0,2);m=A.mean(1,keepdims=True);s=np.maximum(A.std(1,keepdims=True),1e-7);A=(A-m)/s;v=y[:,a:b].transpose(1,0,2);vmean=v.mean(1,keepdims=True);AT=A.transpose(0,2,1);C=np.linalg.solve(AT@A+len(i)*old.RIDGE*np.eye(d),AT@(v-vmean));mu[a:b]=m;sd[a:b]=s;coef[a:b]=C;mean[a:b]=vmean
    require(all(np.isfinite(x).all() for x in (mu,sd,coef,mean)),'finite local fit')
    return dict(mu=mu,sd=sd,coef=coef,mean=mean,cutoff=cut,train_days=len(i),train_last=str(t[i[-1]]))

def predict_local(model,F,B):
    p=B.reshape(len(F),-1,4).copy()
    for a in range(0,F.shape[1],64):
        b=min(a+64,F.shape[1]); E=F[:,a:b].transpose(1,0,2);E=(E-model['mu'][a:b])/model['sd'][a:b];p[:,a:b]+=(E@model['coef'][a:b]+model['mean'][a:b]).transpose(1,0,2)
    p[...,0]=np.clip(100*p[...,0]/old.sat(p[...,1]),0,100);require(np.isfinite(p).all(),'finite prediction');return p.reshape(B.shape)

def main(a):
    require(a.export_experimental,'explicit --export-experimental required')
    paths={k:getattr(a,k) for k in ('train','static','test','sample','champion')}
    for k,p in {**paths,'init52':Path(init.__file__),'init51':Path(old.__file__),'frequency47':Path(freq.__file__)}.items():require(sha(p)==HASH[k],'hash mismatch '+k)
    with zipfile.ZipFile(a.report) as z:
        require(z.testzip() is None,'report CRC');manifest=json.loads(z.read('manifest.json'));ranks=json.loads(z.read('rankings.json'));scores=pd.read_csv(z.open('scores.csv'))
    require(manifest['selected'] is None and manifest['source_sha256']==HASH['init52'],'report source/selection')
    require(manifest['weights']['residual_mixed_frequency']==list(WEIGHTS) and manifest['ridge']==.3 and manifest['frequency_alpha']==.05,'report recipe')
    require(manifest['gate']==dict(mean_recent=.0005,worst_recent=.0002,p10_positive=True,half_min=-.0001,may_nonnegative=True),'original gate')
    rank=next(r for r in ranks if r['recipe']=='residual_mixed_frequency');require(not rank['eligible'],'report gate status')
    for f,d in EXPECTED.items():
        row=scores[(scores.fold==f)&(scores.recipe=='residual_mixed_frequency')];require(len(row)==1 and abs(row.delta.iloc[0]-d)<1e-12,'report fold mismatch');require(row[['p10','half_first','half_last']].min(axis=1).iloc[0]>0,'positive blocks')
    # Fit and verify historical prediction implementation before reading test covariates.
    X,Y,t,s=old.load(a.train,a.static);k=old.zero(t);tz=t[k];F=old.features(X[k],s);B=init.physical(X[k],s)
    cut='2024061500';val=tz[tz>='2024061600'];m=fit_local(F,B,Y[k],tz,cut);p=predict_local(m,F[tz>='2024061600'],B[tz>='2024061600']);ref,_=init.fit(F,B,Y[k],tz,val,cut);diff=float(np.max(np.abs(p-ref)));require(diff<1e-10,'historical implementation mismatch')
    print('HISTORICAL INIT52 implementation max diff',diff,flush=True)
    # Frozen full training cutoff from known competition first prediction timestamp.
    cutoff='2024070100';require(t[-1]<cutoff,'train end');local=fit_local(F,B,Y[k],tz,cutoff);spectral=freq.fit(X,Y,t,cutoff)
    print('FULL fit',local['train_days'],'00 UTC days;',spectral['train_rows'],'hours',flush=True)
    df=pd.read_csv(a.champion,dtype={'id':str},float_precision='round_trip');sample=pd.read_csv(a.sample,dtype={'id':str});require(list(df)==['id','RH','T','U','V'] and np.array_equal(df.id,sample.id) and df.id.is_unique,'IDs');tt=np.unique(df.id.str.slice(0,10));ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in tt for i in range(70) for j in range(35)]);require(len(ids)==646800 and len(tt)==264 and tt[0]=='2024070200' and np.array_equal(ids,df.id.to_numpy()),'ID order')
    with np.load(a.test,allow_pickle=False) as z:
        require(set(z.files)=={'X','times'},'test schema');ts=z['times'].astype(str);ix=np.searchsorted(ts,tt);require(np.all(ix<len(ts)) and np.array_equal(ts[ix],tt),'test alignment');xx=z['X'][ix]
    b=df[['RH','T','U','V']].to_numpy().reshape(len(tt),70,35,4);zero=old.zero(tt);p=predict_local(local,old.features(xx[zero],s),init.physical(xx[zero],s));sp=freq.blend(b,freq.predict(spectral,xx,tt),.05,tt);q=init.blend(sp,p,tt,WEIGHTS)
    require(np.array_equal(q[~zero,...,:2],b[~zero,...,:2]) and np.array_equal(sp[zero],b[zero]),'hour masks');require(np.max(np.abs((q-b)[~zero,...,2:].mean((1,2))))<1e-10,'zero DC');require(np.isfinite(q).all() and q[...,0].min()>=0 and q[...,0].max()<=100,'range')
    out=a.out;out.mkdir(parents=True,exist_ok=True);dst=out/'submission_init52_experimental.csv';tmp=dst.with_suffix('.tmp');df[['RH','T','U','V']]=q.reshape(-1,4);df.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');ck=pd.read_csv(tmp,dtype={'id':str},float_precision='round_trip');require(np.array_equal(ck.id,sample.id) and np.max(abs(ck[['RH','T','U','V']].to_numpy()-q.reshape(-1,4)))<1e-7,'CSV verification');tmp.replace(dst)
    np.savez_compressed(out/'init52_local_full.npz',**local);np.savez_compressed(out/'frequency47_full_model.npz',**spectral)
    meta=dict(status='EXPLORATORY_NOT_GATE_APPROVED',recipe='residual_mixed_frequency',validation_rank=rank,validation_deltas=EXPECTED,gate=manifest['gate'],report_sha256=sha(a.report),input_hashes=HASH,exporter_sha256=sha(Path(__file__)),cutoff=cutoff,local_train_days=int(local['train_days']),spectral_train_rows=int(spectral['train_rows']),historical_local_prediction_max_diff=diff,weights_00_utc=list(WEIGHTS),frequency_alpha=.05,rows=len(df),hours=len(tt),zero_utc_hours=int(zero.sum()),delta_rms=np.sqrt(np.mean((q-b)**2,axis=(0,1,2))).tolist(),delta_max=np.max(abs(q-b),axis=(0,1,2)).tolist(),ranges={v:[float(q[...,j].min()),float(q[...,j].max())] for j,v in enumerate(('RH','T','U','V'))},files={n:sha(out/n) for n in (dst.name,'init52_local_full.npz','frequency47_full_model.npz')},limitations='Frozen report-informed recipe; reused folds, May mixed proxies, no independent holdout. Original validation gate failed. Test covariates used for inference only; no labels, tuning, or upload. Requires FUSION41 base for inference.')
    (out/'init52_export_manifest.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train','static','test','sample','champion','report','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--export-experimental',action='store_true');main(p.parse_args())
