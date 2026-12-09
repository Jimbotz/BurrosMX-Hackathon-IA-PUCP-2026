"""Frozen INIT53 export. Historical fit, test inference only, no upload.
Run with --export-experimental. Requires the exact INIT52 and FUSION41 CSVs.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import init51_cpu as old
import init52_cpu as init
import init53_cpu as new
from export_init52_experimental import fit_local,predict_local,HASH,require,sha
INIT52_SHA='65a2fd31f8590eea5c777263598778a490377b7a872678890384b4c230eea33b'
INIT53_SOURCE='5fd6cc53f5ae35c323356b547b1dc6e2f878dc75169e57b7021866a62064bd73'
EXPECTED={6:.00014880067839802047,2:.00008593011777471838,1:.00018622442051105414,0:.00020701903331156804}

def main(a):
    require(a.export_experimental,'explicit --export-experimental required')
    for k in ('train','static','test','sample','champion'):
        require(sha(getattr(a,k))==HASH[k],'input hash '+k)
    for k,mod in [('init51',old),('init52',init)]:require(sha(Path(mod.__file__))==HASH[k],'source hash '+k)
    require(sha(Path(new.__file__))==INIT53_SOURCE and sha(a.init52)==INIT52_SHA,'INIT53 source / INIT52 CSV hash')
    with zipfile.ZipFile(a.report) as z:
        require(z.testzip() is None,'report CRC');manifest=json.loads(z.read('manifest.json'));ranks=json.loads(z.read('rankings.json'));scores=pd.read_csv(z.open('scores.csv'))
    require(manifest['selected'] is None and manifest['source_sha256']==INIT53_SOURCE and manifest['ridge']==new.RIDGE and manifest['weights']==list(new.WEIGHTS),'report recipe')
    require(manifest['gate']==dict(mean_recent=.0005,worst_recent=.0002,p10_positive=True,half_min=-.0001,may_nonnegative=True),'gate')
    require(len(ranks)==1 and not ranks[0]['eligible'] and len(scores)==4,'report selection')
    for f,d in EXPECTED.items():
        r=scores[scores.fold==f];require(len(r)==1 and abs(r.delta.iloc[0]-d)<1e-12 and r[['p10','half_first','half_last']].min(axis=1).iloc[0]>0,'validation fold')
    X,Y,t,s=old.load(a.train,a.static); k=old.zero(t);tz=t[k];F=old.features(X[k],s);B=init.physical(X[k],s)
    cut='2024061500';j=tz>='2024061600';ref,_=new.fit_new(F,B,Y[k],tz,tz[j],cut)
    saved=old.RIDGE
    try:
        old.RIDGE=new.RIDGE;historic=fit_local(F,B,Y[k],tz,cut);diff=float(np.max(abs(predict_local(historic,F[j],B[j])-ref)));require(diff<1e-10,'historical predictor mismatch')
        local=fit_local(F,B,Y[k],tz,'2024070100')
    finally:old.RIDGE=saved
    require(t[-1]<'2024070100' and local['train_days']==123,'full training cutoff')
    base=pd.read_csv(a.champion,dtype={'id':str},float_precision='round_trip');prev=pd.read_csv(a.init52,dtype={'id':str},float_precision='round_trip');sample=pd.read_csv(a.sample,dtype={'id':str});cols=['RH','T','U','V']
    require(list(prev)==list(base)==['id',*cols] and prev.id.is_unique and np.array_equal(prev.id,base.id) and np.array_equal(prev.id,sample.id),'CSV IDs')
    tt=np.unique(prev.id.str.slice(0,10));ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in tt for i in range(70) for j in range(35)]);require(len(tt)==264 and len(ids)==646800 and np.array_equal(ids,prev.id),'ID order')
    z0=old.zero(tt);tz0=tt[z0]
    with np.load(a.test,allow_pickle=False) as z:
        require(set(z.files)=={'X','times'},'test schema');ts=z['times'].astype(str);ix=np.searchsorted(ts,tz0);require(np.all(ix<len(ts)) and np.array_equal(ts[ix],tz0),'test alignment');xx=z['X'][ix]
    f=old.features(xx,s);b=init.physical(xx,s);p=predict_local(local,f,b)
    x=base[cols].to_numpy().reshape(len(tt),70,35,4);v=prev[cols].to_numpy().reshape(x.shape)
    # Rebuild INIT52 00 UTC for exact recipe verification; do not refit spectral model.
    control=fit_local(F,B,Y[k],tz,'2024070100');p52=predict_local(control,f,b);w52=np.array(init.WEIGHTS['residual_mixed_frequency']);repro=float(np.max(abs(v[z0]-((1-w52)*x[z0]+w52*p52))));require(repro<1e-7,'INIT52 reconstruction')
    q=v.copy();w=np.array(new.WEIGHTS);q[z0]=(1-w)*x[z0]+w*p
    require(np.array_equal(q[~z0],v[~z0]) and np.isfinite(q).all() and q[...,0].min()>=0 and q[...,0].max()<=100,'mask/range')
    out=a.out;out.mkdir(parents=True,exist_ok=True);dst=out/'submission_init53_experimental.csv';tmp=dst.with_suffix('.tmp');prev[cols]=q.reshape(-1,4);prev.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');ck=pd.read_csv(tmp,dtype={'id':str},float_precision='round_trip');c=ck[cols].to_numpy().reshape(q.shape);require(np.array_equal(ck.id,sample.id) and np.array_equal(c[~z0],v[~z0]) and np.max(abs(c-q))<1e-7,'output verification');tmp.replace(dst)
    model=out/'init53_local_full.npz';np.savez_compressed(model,**local)
    meta=dict(status='EXPLORATORY_NOT_GATE_APPROVED',recipe='local_residual_ridge003',validation_rank=ranks[0],validation_rows=scores.to_dict('records'),mean_cumulative_June_vs_fusion41=float(scores[scores.fold.isin([0,1])].delta_vs_fusion41.mean()),gate=manifest['gate'],report_sha256=sha(a.report),source_sha256=INIT53_SOURCE,exporter_sha256=sha(Path(__file__)),input_hashes={**{k:HASH[k] for k in ('train','static','test','sample','champion')},'init52':INIT52_SHA},cutoff='2024070100',train_days=int(local['train_days']),ridge=new.RIDGE,weights_00_utc=list(new.WEIGHTS),frequency_alpha=.05,historical_prediction_max_diff=diff,init52_reconstruction_max_diff=repro,rows=len(ck),hours=len(tt),modified_hours=int(z0.sum()),delta_rms_vs_init52=np.sqrt(np.mean((c-v)**2,axis=(0,1,2))).tolist(),delta_max_vs_init52=np.max(abs(c-v),axis=(0,1,2)).tolist(),ranges={col:[float(c[...,j].min()),float(c[...,j].max())] for j,col in enumerate(cols)},files={dst.name:sha(dst),model.name:sha(model)},limitations='Incremental gate failed; cumulative bootstrap not evaluated; reused folds; early historical proxies negative, May mixed proxies. Historical labels only; test covariates used for inference only. Nonzero UTC rows exactly INIT52; requires FUSION41 base and frozen FREQUENCY47 for arbitrary new inputs.')
    (out/'init53_export_manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train','static','test','sample','champion','init52','report','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--export-experimental',action='store_true');main(p.parse_args())
