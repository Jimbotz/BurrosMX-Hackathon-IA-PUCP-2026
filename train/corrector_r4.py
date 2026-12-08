"""Stacking residual sobre promedio FIJO de modelos fuera de muestra. F2 fit/F1 select/F0 retrospectivo.
No usa la prediccion R3 optimizada sobre F1/F2 como entrada de entrenamiento.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
import lightgbm as lgb
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parent))
from resumen_noche import load_fold
from cpu_noche import masks,score
from modelo import grid,interp,hour,static_feats,windows
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs'; VARS=['RH','T','U','V']
MEMBERS=['n_ref96','n_recent14','n_convlstm','n_window','r2_refwind','r2_refinit','r2_conv14','r2_convx','r3_wind_bias14','r3_wind_init','r3_causal_wind','r3_wide128_ref','r3_phys_deep','r3_phys14']

def aggregate(preds):
    mean=np.zeros(preds[0].shape,np.float32); var=np.zeros_like(mean)
    for i,p in enumerate(preds,1):
        if not np.isfinite(p).all():raise ValueError('pred no finita')
        d=p-mean; mean+=d/i;var+=d*(p-mean)
    return mean,np.sqrt(np.maximum(var/len(preds),0))

def features(P,spread,X,t,st):
    G=grid(st); X=np.asarray(X,dtype=np.float32); I=interp(X,G); W=windows(X,t,[-3,3],True); ini=interp(W[:,2],G); trend=interp(W[:,1]-W[:,0],G)
    # hours/cell IDs, topography, mean disagreement, temporal context, region-wide flow
    h=hour(t); ang=h*2*np.pi/24; T=np.column_stack([np.sin(ang),np.cos(ang),h,np.mean(X,(1,2)),np.std(X,(1,2))]).astype(np.float32)
    yy,xx=np.indices((70,35)); S=np.column_stack([static_feats(st['dem'],True).reshape(-1,2450).T,yy.ravel()/69,xx.ravel()/34]).astype(np.float32)
    D=np.concatenate([P,spread,I,P-I,I-ini,trend,np.hypot(P[...,2],P[...,3])[...,None]],axis=-1).reshape(len(t),2450,-1).astype(np.float32)
    return D,S,T

def matrix(F,ti,pi):
    D,S,T=F; return np.column_stack([D[ti,pi],S[pi],T[ti]]).astype(np.float32)

def sample(F,P,Y,t,n,seed):
    ids=np.flatnonzero(hour(t)%3==0); r=np.random.default_rng(seed); k=min(n,len(ids)*2450); sel=r.choice(len(ids)*2450,k,replace=False); ti=ids[sel//2450];pi=sel%2450
    return matrix(F,ti,pi),(Y-P).reshape(-1,2450,4)[ti,pi].astype(np.float32)

def fit(M,R,threads,leaves,trees):
    bs=[]
    for j in range(4):
        d=lgb.Dataset(M,label=R[:,j].copy()); b=lgb.train(dict(objective='regression',learning_rate=.025,num_leaves=leaves,min_data_in_leaf=300,lambda_l2=12,feature_fraction=.85,bagging_fraction=.8,bagging_freq=1,force_col_wise=True,num_threads=threads,verbosity=-1,seed=124),d,num_boost_round=trees);bs.append(b); print('Corrector variable',VARS[j],'OK',flush=True)
    return bs

def predict(bs,F,P,threads):
    out=np.empty_like(P); n=len(P)
    for start in range(0,n,8):
        ix=np.arange(start,min(start+8,n)); m=matrix(F,np.repeat(ix,2450),np.tile(np.arange(2450),len(ix)))
        for j,b in enumerate(bs):out[ix,:,:,j]=b.predict(m,num_threads=threads).reshape(len(ix),70,35)
    if not np.isfinite(out).all():raise ValueError('residuo no finito')
    return out

def apply(P,R,a):
    z=P+R*np.asarray(a,np.float32);z[...,0]=z[...,0].clip(0,100);return z

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=6);ap.add_argument('--samples',type=int,default=350000);a=ap.parse_args()
    tr=np.load(ROOT/'data/train.npz'); X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str); st=dict(np.load(ROOT/'data/static.npz')); out=RUNS/'corrector_r4';out.mkdir(exist_ok=True)
    def fold(f):
        preds=[load_fold(n,f,t)[0] for n in MEMBERS]; _,v,_,_=masks(t,f); p,s=aggregate(preds)
        # use complete GFS input for initial and lag windows, then slice target times
        G=grid(st); W=windows(X,t,[-3,3],True)
        # features() would use fallback at fold boundaries; use entire X context via explicit optional patch below
        ff=features(p,s,X[v],t[v],st); I=interp(X[v],G); ini=interp(W[v,2],G); trend=interp(W[v,1]-W[v,0],G);ff[0][...,16:20]=(I-ini).reshape(-1,2450,4);ff[0][...,20:24]=trend.reshape(-1,2450,4)
        return p,Y[v],t[v],ff
    with threadpool_limits(limits=a.threads):
        p2,y2,t2,f2=fold(2); M2,R2=sample(f2,p2,y2,t2,a.samples,12);del p2,y2,t2,f2
        p1,y1,t1,f1=fold(1);M1,R1=sample(f1,p1,y1,t1,a.samples,13)
        candidates=[]; base=score(p1,y1,t1)['val'];print('F1 base fija',base,flush=True)
        for leaves,trees in [(15,200),(31,350),(63,500)]:
            bs=fit(M2,R2,a.threads,leaves,trees); res=predict(bs,f1,p1,a.threads)
            for alpha in [0.,.25,.5,.75,1.]:
                sc=score(apply(p1,res,alpha),y1,t1)['val'];candidates.append(dict(leaves=leaves,trees=trees,alpha=alpha,selection_f1=sc));print(candidates[-1],flush=True)
            del bs,res
        df=pd.DataFrame(candidates).sort_values('selection_f1',ascending=False);df.to_csv(out/'candidates.csv',index=False);best=df.iloc[0].to_dict();del p1,y1,t1,f1
        M=np.concatenate([M2,M1]);R=np.concatenate([R2,R1]);del M2,M1,R2,R1
        bs=fit(M,R,a.threads,int(best['leaves']),int(best['trees']));del M,R
        for j,b in enumerate(bs):b.save_model(str(out/f'residual_{j}.txt'))
        p0,y0,t0,f0=fold(0); c=apply(p0,predict(bs,f0,p0,a.threads),best['alpha']); rows=[dict(candidate='fixed_base',**score(p0,y0,t0)),dict(candidate='corrected',**score(c,y0,t0))]
        np.save(out/'val_pred.npy',c);np.save(out/'val_times.npy',t0); del p0,y0,t0,f0,c
        pd.DataFrame(rows).to_csv(out/'report.csv',index=False);print(rows,flush=True)
        te=np.load(ROOT/'data/test.npz');xt,tt=te['X'],te['times'].astype(str);pp=[np.load(RUNS/('full_'+n)/'test_pred.npy',mmap_mode='r') for n in MEMBERS]; assert all(p.shape==(len(tt),70,35,4) for p in pp)
        p,s=aggregate(pp); ft=features(p,s,xt,tt,st); c=apply(p,predict(bs,ft,p,a.threads),best['alpha']);np.save(out/'test_pred.npy',c)
        sampledf=pd.read_csv(ROOT/'data/sample_submission.csv');parts=sampledf.id.str.split('_',expand=True);ti=parts[0].map({k:i for i,k in enumerate(tt)});assert ti.notna().all() and sampledf.id.is_unique and len(sampledf)==646800
        sampledf[VARS]=c[ti.to_numpy(),parts[1].astype(int).to_numpy(),parts[2].astype(int).to_numpy()];sampledf.to_csv(RUNS/'submission_r4_corrector.csv',index=False,float_format='%.5f')
        (out/'plan.json').write_text(json.dumps(dict(members=MEMBERS,**best,protocol='fixed equal base; fit residual f2 select f1; refit f2+f1; f0 exploratory'),indent=2));print('Corrector terminado',flush=True)
if __name__=='__main__':main()
