"""Modelos CPU independientes: ridge de campo completo y boosting residual por píxel."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from modelo import coarse_feats, windows, grid, interp, static_feats, hour
from modelo_r3 import physics_features
REF=np.array([25.360,2.0652,2.6776,2.0876],np.float32)
FOLDS={0:('2024061600','2024070100'),1:('2024060100','2024061600'),2:('2024051600','2024060100')}

def masks(t,fold,full=False):
    ts=pd.to_datetime(t,format='%Y%m%d%H'); lo=ts.max()+pd.Timedelta(hours=1) if full else pd.to_datetime(FOLDS[fold][0],format='%Y%m%d%H'); hi=lo if full else pd.to_datetime(FOLDS[fold][1],format='%Y%m%d%H')
    return np.ones(len(t),bool) if full else np.asarray(ts<lo-pd.Timedelta(hours=24)), np.asarray((ts>=lo)&(ts<hi)), ts,lo

def score(P,Y,t):
    m=hour(t)%3==0; r=np.sqrt(np.mean((P[m]-Y[m])**2,axis=(0,1,2),dtype=np.float64)); return {'val':float(1-(r/REF).mean()),'rmse':r.tolist()}

def coarse(X,t):
    C=coarse_feats(X,t,['vap','daily','wind']); W=windows(C,t,[-3,0,3],True)
    # campo global completo, con meteorología regional en componentes principales
    return W, W.reshape(len(X),-1).astype(np.float32)

def global_design(z,t):
    h=hour(t); a=h*2*np.pi/24; cs=np.stack([np.sin(a),np.cos(a),np.sin(2*a),np.cos(2*a)],1).astype(np.float32)
    return np.concatenate([np.ones((len(t),1),np.float32),cs,z,z*cs[:,0:1],z*cs[:,1:2],z*cs[:,2:3],z*cs[:,3:4]],1)

def fit_transform_global(raw,train,ncomp):
    scaler=StandardScaler().fit(raw[train]); x=scaler.transform(raw).astype(np.float32); pca=PCA(n_components=min(ncomp,train.sum()-1,x.shape[1]),svd_solver='randomized',random_state=13).fit(x[train]); return scaler,pca,pca.transform(x).astype(np.float32)

def fit_base(X,Y,t,st,trn,ts,end,days):
    I=interp(X,grid(st)); D=Y-I; h=hour(t); recent=trn&np.asarray(ts>=end-pd.Timedelta(days=days)); bias=np.stack([D[recent&(h==k)].mean(0) if (recent&(h==k)).any() else D[trn&(h==k)].mean(0) for k in range(24)]).astype(np.float32)
    return I+bias[h],bias

def pixel_features(X,t,st,W,z,bias):
    # Precompute only fine-grid dynamic inputs; gather sampled rows in matrix().
    G=grid(st); h=hour(t); curr=interp(X,G); B=curr+bias[h]
    # local weather, tendency, initial condition, daily mean, vapor and wind speed
    lag0=interp(W[:,0,:,:,:4],G); lag2=interp(W[:,2,:,:,:4],G); init=interp(W[:,3,:,:,:4],G)
    # coarse feature order X(4), wind(3), vap(2), daily(4)
    extra=interp(W[:,1,:,:,4:],G)
    phys=physics_features(X,t,st,curr)
    d=np.concatenate([B,curr,lag2-lag0,curr-init,extra,phys],-1).astype(np.float32)
    del phys
    dem=static_feats(st['dem'],True).transpose(1,2,0).reshape(2450,-1)
    rr,cc=np.meshgrid(np.linspace(-1,1,70),np.linspace(-1,1,35),indexing='ij'); S=np.column_stack([dem,rr.ravel(),cc.ravel()]).astype(np.float32)
    ang=h*2*np.pi/24; time=np.column_stack([np.sin(ang),np.cos(ang),np.sin(2*ang),np.cos(2*ang),h,z[:,:16]]).astype(np.float32)
    return B,d.reshape(len(X),2450,-1),S,time

def matrix(d,S,time,ti,pi): return np.column_stack([d[ti,pi],S[pi],time[ti]]).astype(np.float32)

def boost_predict(boosters,B,d,S,time,indices,threads):
    out=np.empty((len(indices),70,35,4),np.float32)
    for k in range(0,len(indices),16):
        ix=indices[k:k+16]; ti=np.repeat(ix,2450); pi=np.tile(np.arange(2450),len(ix)); M=matrix(d,S,time,ti,pi)
        for j,b in enumerate(boosters): out[k:k+len(ix),:,:,j]=B[ix,:,:,j]+b.predict(M,num_threads=threads).reshape(-1,70,35)
    return out

def predict_saved(folder,X,t,st,threads=4,indices=None):
    """Inferencia sin train.npz: utiliza solo parámetros aprendidos, no ejemplos."""
    folder=Path(folder); a=json.loads((folder/'args.json').read_text()); s=np.load(folder/'stats.npz'); W,raw=coarse(X,t); z=((raw-s['mean'])/s['std']-s['pca_mean'])@s['pca_components'].T; B=interp(X,grid(st))+s['bias'][hour(t)]
    indices=np.arange(len(t)) if indices is None else np.asarray(indices)
    if a['kind']=='ridge': P=B[indices]+(global_design(z,t)[indices]@s['coef']).reshape(-1,70,35,4)
    else:
        import lightgbm as lgb
        bs=[lgb.Booster(model_file=str(folder/f'boost_{j}.txt')) for j in range(4)]; B,d,S,tf=pixel_features(X,t,st,W,z,s['bias']); P=boost_predict(bs,B,d,S,tf,indices,threads)
    P[...,0]=P[...,0].clip(0,100); return P.astype(np.float32)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--name',required=True); p.add_argument('--kind',choices=['ridge','boost'],required=True); p.add_argument('--fold',type=int,default=0); p.add_argument('--full',action='store_true'); p.add_argument('--threads',type=int,default=8); p.add_argument('--samples',type=int,default=700000); p.add_argument('--trees',type=int,default=650); p.add_argument('--components',type=int,default=48); p.add_argument('--alpha',type=float,default=15); p.add_argument('--bias_days',type=int,default=30); p.add_argument('--seed',type=int,default=13); p.add_argument('--leaves',type=int,default=63); p.add_argument('--min_leaf',type=int,default=150); p.add_argument('--eta',type=float,default=.035); a=p.parse_args(); a.physics=True; torch.set_num_threads(min(a.threads,4))
    out=ROOT/'train/runs'/a.name; out.mkdir(parents=True,exist_ok=True); conf=out/'args.json'
    if conf.exists() and json.loads(conf.read_text())!=vars(a): raise ValueError('Cambió la configuración; usa otro nombre')
    conf.write_text(json.dumps(vars(a),indent=2)); tr=np.load(ROOT/'data/train.npz'); st=dict(np.load(ROOT/'data/static.npz')); X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str); trn,val,ts,end=masks(t,a.fold,a.full); assert trn.any() and (a.full or val.any())
    W,raw=coarse(X,t); scaler,pca,z=fit_transform_global(raw,trn,a.components); del raw
    B,bias=fit_base(X,Y,t,st,trn,ts,end,a.bias_days); s=dict(mean=scaler.mean_.astype(np.float32),std=scaler.scale_.astype(np.float32),pca_mean=pca.mean_.astype(np.float32),pca_components=pca.components_.astype(np.float32),bias=bias)
    if a.kind=='ridge':
        Z=global_design(z,t); A=Z[trn].astype(np.float64); R=(Y[trn]-B[trn]).reshape(trn.sum(),-1).astype(np.float32)
        # Ridge multioutput: pesos iguales por tiempo; interacción con ciclo diurno.
        gram=A.T@A; reg=np.eye(gram.shape[0])*a.alpha; reg[0,0]=0
        coef=solve(gram+reg,A.T@R,assume_a='pos').astype(np.float32); s['coef']=coef; del R,A
    else:
        import lightgbm as lgb
        B,d,S,tf=pixel_features(X,t,st,W,z,bias); rng=np.random.default_rng(a.seed); ids=np.where(trn)[0]; n=min(a.samples,len(ids)*2450); ix=rng.choice(len(ids)*2450,n,replace=False); ti=ids[ix//2450]; pi=ix%2450; M=matrix(d,S,tf,ti,pi); R=(Y.reshape(-1,2450,4)[ti,pi]-B.reshape(-1,2450,4)[ti,pi]); del d,S,tf,W
        for j in range(4):
            dest=out/f'boost_{j}.txt'
            if dest.exists(): print('Reutilizando',dest,flush=True); continue
            ds=lgb.Dataset(M,label=R[:,j].copy()); b=lgb.train(dict(objective='regression',metric='rmse',learning_rate=a.eta,num_leaves=a.leaves,min_data_in_leaf=a.min_leaf,feature_fraction=.85,bagging_fraction=.85,bagging_freq=1,lambda_l2=5,num_threads=a.threads,verbosity=-1,seed=a.seed,force_col_wise=True),ds,num_boost_round=a.trees,callbacks=[lgb.log_evaluation(100)])
            temp=out/f'boost_{j}.tmp'; b.save_model(str(temp)); temp.replace(dest); print('Variable terminada',j,flush=True); del ds,b
        del M,R
    np.savez(out/'stats.npz',**s)
    if a.full:
        te=np.load(ROOT/'data/test.npz'); P=predict_saved(out,te['X'],te['times'].astype(str),st,a.threads); assert np.isfinite(P).all(); np.save(out/'test_pred.npy',P); row={'name':a.name,'full':True}
    else:
        # Use all input times to preserve lag context at validation boundaries, then select val.
        P=predict_saved(out,X,t,st,a.threads,np.flatnonzero(val)); assert np.isfinite(P).all(); np.save(out/'val_pred.npy',P); np.save(out/'val_times.npy',t[val]); row={'name':a.name,'protocol':'forward',**score(P,Y[val],t[val])}
    (out/'result.json').write_text(json.dumps(row,indent=2)); (out/'DONE').write_text('ok'); print(row,flush=True)
if __name__=='__main__': main()
