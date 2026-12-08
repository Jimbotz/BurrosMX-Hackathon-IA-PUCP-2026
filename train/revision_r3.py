"""Diagnostico retrospectivo de R2/R3 sobre fold 0. No optimiza contra Kaggle.
Ejecutar desde la raiz con python train/revision_r3.py.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from adaptativo_r3 import ROOT, RUNS, VARS, zones, combine, fixed
from resumen_noche import load_fold
from cpu_noche import masks, REF
from modelo import hour


def read_spec(path, label):
    return json.loads(path.read_text(encoding='utf-8'))['candidates'][label]


def r2_spec():
    old=json.loads((RUNS/'pesos_ronda2.json').read_text(encoding='utf-8'))
    names=[k.removeprefix('full_') for k in old]
    w,b=fixed(names,old)
    return dict(names=['full_'+n for n in names],weights=w.tolist(),bias=b.tolist())


def pred(spec, f, times, tt, z):
    names=spec['names']; w=np.asarray(spec['weights']); b=np.asarray(spec['bias'])
    assert w.shape==(8,3,4,len(names)) and b.shape==(8,3,4)
    assert np.isfinite(w).all() and np.isfinite(b).all() and (w>=0).all() and np.allclose(w.sum(-1),1)
    pp=[load_fold(n.removeprefix('full_'),f,times)[0] for n in names]
    return combine(pp,tt,z,w,b)


def score_from(sse,n):
    rmse=np.sqrt(np.asarray(sse,dtype=np.float64)/np.asarray(n)[...,None]); return 1-(rmse/REF).mean(axis=-1),rmse


def boot_days(a,b,n,draws=5000,block=3):
    """Paired circular moving-block bootstrap of sorted observed UTC dates."""
    d=len(n)
    if d<2: raise ValueError('Dias insuficientes')
    block=min(block,d); rng=np.random.default_rng(210)
    starts=rng.integers(d,size=(draws,int(np.ceil(d/block))))
    ix=((starts[...,None]+np.arange(block))%d).reshape(draws,-1)[:,:d]
    aa,_=score_from(a[ix].sum(1),n[ix].sum(1)); bb,_=score_from(b[ix].sum(1),n[ix].sum(1))
    diff=bb-aa
    return float(np.quantile(diff,.025)),float(np.quantile(diff,.975)),float(np.mean(diff>0))


def summarize(P,Y,tt,z):
    hh=hour(tt); days=np.asarray(tt).astype(str); days=np.array([s[:8] for s in days]); uniq=np.unique(days)
    sq=(P.astype(np.float64)-Y.astype(np.float64))**2
    sse=np.stack([sq[days==d].sum((0,1,2)) for d in uniq]); n=np.array([int((days==d).sum())*2450 for d in uniq]); out=[]
    for h in range(0,24,3):
        for j in [-1,0,1,2]:
            mask=(hh==h); pix=np.ones(z.shape,bool) if j==-1 else z==j
            a=sq[mask][:,pix,:]; count=a.shape[0]*a.shape[1]
            if count:
                ss,rm=score_from(a.sum((0,1)),count); out.append(dict(hour=h,zone=j,n=count,score=float(ss),**dict(zip(VARS,rm))))
    return uniq,sse,n,out


def read_csv_checked(path, ref):
    df=pd.read_csv(path,dtype={'id':str}); assert list(df.columns)==list(ref.columns),path
    assert df.id.equals(ref.id) and df.id.is_unique,path
    x=df[VARS].to_numpy(dtype=np.float64); assert np.isfinite(x).all() and ((x[:,0]>=0)&(x[:,0]<=100)).all(),path
    return x


def export_hybrid():
    ref=pd.read_csv(ROOT/'data/sample_submission.csv',dtype={'id':str}); assert len(ref)==646800 and ref.id.is_unique
    p2=RUNS/'submission_BurrosMX_R2_25modelos.csv'; p3=RUNS/'submission_r3_final_plan_adaptive.csv'
    a=read_csv_checked(p2,ref); b=read_csv_checked(p3,ref)
    for label,x in [('R2',a),('R3',b)]: print(label,'OK',x.shape,flush=True)
    print('RMSE de diferencias R2/R3 (no es error real):',dict(zip(VARS,np.sqrt(((a-b)**2).mean(0)))),flush=True)
    out=ref.copy();out[VARS]=.5*a+.5*b
    path=RUNS/'submission_revision_r3_hibrido50.csv';out.to_csv(path,index=False,float_format='%.5f');print('CSV hibrido:',path,flush=True)
    (RUNS/'revision_r3_hibrido50.json').write_text(json.dumps({'method':'fixed 50/50 blend of two physical predictions after RH clipping','parents':['pesos_ronda2.json','r3_final_plan.json:adaptive'],'alpha':.5},indent=2),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--threads',type=int,default=4);ap.add_argument('--bootstrap',type=int,default=5000);ap.add_argument('--csv-only',action='store_true');a=ap.parse_args()
    with threadpool_limits(limits=a.threads):
        if a.csv_only: return export_hybrid()
        tr=np.load(ROOT/'data/train.npz');times=tr['times'].astype(str);z=zones(np.load(ROOT/'data/static.npz')['dem']);_,v,_,_=masks(times,0);tt=times[v];sel=hour(tt)%3==0;Y=tr['Y'][v][sel]; ts=tt[sel]
        sp={'R2':r2_spec(),'R3_pre':read_spec(RUNS/'r3_pre_plan.json','adaptive'),'R3':read_spec(RUNS/'r3_final_plan.json','adaptive'),'core6':read_spec(RUNS/'r3_final_plan.json','core6')}
        predictions={}
        for label,s in sp.items():
            print('Cargando',label,flush=True); predictions[label]=pred(s,0,times,tt,z)[sel]
        predictions['hibrido50']=.5*predictions['R2']+.5*predictions['R3']
        results={};summary=[];detail=[];byday=[]
        for label,p in predictions.items():
            if not np.isfinite(p).all():raise ValueError(label+' no finito')
            d,s,n,rows=summarize(p,Y,ts,z);results[label]=(d,s,n);sc,rm=score_from(s.sum(0),n.sum());summary.append(dict(candidate=label,score=float(sc),**dict(zip(VARS,rm))));detail.extend(dict(candidate=label,**r) for r in rows)
            for day,ds,dn in zip(d,s,n):
                ss,rr=score_from(ds,dn);byday.append(dict(candidate=label,date=day,n=dn,score=float(ss),**dict(zip(VARS,rr))))
        d,s,n=results['R2']; base=summary[0]['score']; intervals=[]
        for row in summary[1:]:
            label=row['candidate']; dd,ss,nn=results[label];assert np.array_equal(d,dd) and np.array_equal(n,nn)
            lo,hi,p=boot_days(s,ss,n,a.bootstrap,3);intervals.append(dict(candidate=label,delta=row['score']-base,bootstrap_p025=lo,bootstrap_p975=hi,fraction_positive=p,days=len(n)))
        frames={'summary':pd.DataFrame(summary),'hour_height':pd.DataFrame(detail),'days':pd.DataFrame(byday),'bootstrap':pd.DataFrame(intervals)}
        for label,df in frames.items():df.to_csv(RUNS/f'revision_r3_{label}.csv',index=False)
        print(frames['summary'].to_string(index=False));print(frames['bootstrap'].to_string(index=False));print('Fold 0 exploratorio, no prueba independiente; bootstrap descriptivo con bloques de 3 dias observados.');export_hybrid()

if __name__=='__main__':main()
