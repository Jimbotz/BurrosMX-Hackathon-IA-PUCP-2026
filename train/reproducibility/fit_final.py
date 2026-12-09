"""Re-fit the actual final correctors from original official training data.
This is not a reconstruction of upstream neural training or the OOF predictions.
Original formulas: INIT51/52/53 exporters, FREQUENCY47 and SPLIT81.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='4'
import sys,json
from pathlib import Path
import numpy as np
from scipy.fft import dctn
from scipy.linalg import solve
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'recetas'))
import init51_cpu as old
import init52_cpu as init
import cross78 as cross
import split81 as split
from temporal71_pilot import FOLDS

def fit_init53(train,static):
    X,Y,t,s=old.load(train,static);cut='2024070100';assert t[-1]<cut
    k=old.zero(t);F=old.features(X[k],s);B=init.physical(X[k],s);tz=t[k];i=np.flatnonzero(tz<cut)
    y=Y[k][i].astype(float);y[...,0]=y[...,0]/100*old.sat(y[...,1]);y=(y-B[i]).reshape(len(i),-1,4)
    n,d=F.shape[1:];mu=np.empty((n,1,d));sd=mu.copy();coef=np.empty((n,d,4));mean=np.empty((n,1,4))
    for a in range(0,n,64):
        b=min(a+64,n);A=F[i,a:b].transpose(1,0,2);m=A.mean(1,keepdims=True);s0=np.maximum(A.std(1,keepdims=True),1e-7);A=(A-m)/s0;v=y[:,a:b].transpose(1,0,2);vm=v.mean(1,keepdims=True);AT=A.transpose(0,2,1);mu[a:b]=m;sd[a:b]=s0;coef[a:b]=np.linalg.solve(AT@A+len(i)*.03*np.eye(d),AT@(v-vm));mean[a:b]=vm
    local=dict(mu=mu,sd=sd,coef=coef,mean=mean,cutoff=cut,train_days=len(i),train_last=str(tz[i[-1]]))
    z=dctn(X.astype(float),axes=(1,2),norm='ortho')[:,:6,:6,:].reshape(len(X),-1);mu=z.mean(0);sd=np.maximum(z.std(0),1e-6);z=(z-mu)/sd;h=np.array([int(v[-2:]) for v in t])*2*np.pi/24;H=np.column_stack([np.sin(h),np.cos(h),np.sin(2*h),np.cos(2*h)]);A=np.column_stack([z,H,*[.5*z*H[:,i,None] for i in range(4)]])
    target=dctn(Y[...,2:].astype(float),axes=(1,2),norm='ortho').reshape(len(X),-1);mean=target.mean(0);G=A.T@A;G.flat[::len(G)+1]+=.30*len(X);C=solve(G,A.T@(target-mean),assume_a='pos');spec=dict(mu=mu,sd=sd,coef=C,mean=mean,shape=np.asarray(Y.shape[1:3]),cutoff=cut,train_rows=len(X),train_last=str(t[-1]));return local,spec

def fit_split81(train,static,proxy):
    X,Y,t,s=old.load(train,static);hist={'linear':[],'spectral':[]}
    with np.load(proxy,allow_pickle=False) as pr:
        for f in FOLDS:
            tt=pr[f't{f}'].astype(str);ix=np.searchsorted(t,tt);assert np.array_equal(t[ix],tt);x,_,ok=cross.features(X,t,s,tt);p=pr[f'p{f}'];y=Y[ix];assert p.shape==y.shape
            for m in hist:hist[m].extend(split.summaries(split.extra(x,m),y,p,tt,ok))
            print('Fit statistics fold',f,flush=True)
    return {m:split.fit(v,'9999999999') for m,v in hist.items()}

def verify_fit(local,spec,models):
    result={}
    for label,fitted,filename in [('local',local,'init53_local_full.npz'),('spectral',spec,'frequency47_full_model.npz')]:
        with np.load(HERE/'correctores'/filename,allow_pickle=False) as ref:
            for k in ('mu','sd','coef','mean'):
                result[label+'_'+k]=float(np.max(np.abs(fitted[k]-ref[k])));assert np.allclose(fitted[k],ref[k],rtol=2e-7,atol=2e-8),(label,k,result[label+'_'+k])
    manifest=json.loads((HERE/'split81_export_manifest.json').read_text());ref={'linear':manifest['linear_fit'],'spectral':manifest['models']['split81_tu']['fit']}
    for m,fitted in models.items():
        diff=[]
        for h,(sd,w) in fitted.items():
            a,b=map(np.asarray,ref[m][str(h)]);diff.extend([float(np.max(abs(a-sd))),float(np.max(abs(b-w)))]);assert np.allclose(a,sd,rtol=2e-7,atol=2e-8) and np.allclose(b,w,rtol=2e-7,atol=2e-8)
        result['split81_'+m]=max(diff)
    return result
