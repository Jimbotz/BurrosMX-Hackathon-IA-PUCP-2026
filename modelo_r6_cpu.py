"""Kernel and analog residual-field regression. No test labels, no external data."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from modelo import coarse_feats, windows, hour, grid, interp
from modelo_r6 import context


def design(X,t,mode):
    C=coarse_feats(X,t,['wind','vap','daily'])
    if mode=='day': W=context(C,t,{'day_r6':True})
    else: W=windows(C,t,[-3,0,3],True)
    return W.reshape(len(t),-1).astype(np.float32)


def dist(a,b,ha,hb,phase):
    d=cdist(a,b,'sqeuclidean')/max(a.shape[1],1)
    gap=np.abs(ha[:,None]-hb[None,:]); gap=np.minimum(gap,24-gap)
    return d+phase*(2-2*np.cos(2*np.pi*gap/24))


def fit(X,Y,t,st,mask,cfg):
    raw=design(X,t,cfg['context']); raw0=raw[mask]; scaler=StandardScaler().fit(raw0); x=scaler.transform(raw0).astype(np.float32)
    pca=PCA(n_components=min(cfg['components'],len(x)-1,x.shape[1]),svd_solver='randomized',random_state=42).fit(x); z=pca.transform(x).astype(np.float32); z/=np.maximum(z.std(0),1e-5) if cfg['whiten'] else max(float(z.std()),1e-5)
    # Use the same scale when transforming queries.
    zs=pca.transform(x).std(0) if cfg['whiten'] else np.array(pca.transform(x).std()); zs=np.maximum(zs,1e-5).astype(np.float32)
    X0=X[mask]; y=Y[mask]; tt=t[mask]; h=hour(tt); D=y-interp(X0,grid(st))
    import pandas as pd
    ts=pd.to_datetime(tt,format='%Y%m%d%H'); recent=np.asarray(ts>=ts.max()-pd.Timedelta(days=cfg['bias_days']))
    bias=np.stack([D[recent&(h==k)].mean(0) if (recent&(h==k)).any() else D[h==k].mean(0) for k in range(24)]).astype(np.float32)
    R=(D-bias[h]).reshape(len(h),-1).astype(np.float32)
    if cfg['kind']=='kernel':
        K=np.exp(-dist(z,z,h,h,cfg['phase'])/cfg['bandwidth']).astype(np.float32); K.flat[::len(K)+1]+=cfg['alpha']; R=solve(K,R,assume_a='pos',overwrite_a=True,overwrite_b=True,check_finite=False).astype(np.float32)
    return dict(mean=scaler.mean_.astype(np.float32),sd=scaler.scale_.astype(np.float32),pmean=pca.mean_.astype(np.float32),components=pca.components_.astype(np.float32),zs=zs,z=z,h=h,bias=bias,coef=R)


def predict(X,t,st,s,cfg):
    raw=design(X,t,cfg['context']); z=(((raw-s['mean'])/s['sd']-s['pmean'])@s['components'].T)/s['zs']; h=hour(t); out=interp(X,grid(st))+s['bias'][h]; flat=out.reshape(len(t),-1)
    for i in range(0,len(t),32):
        j=slice(i,i+32); d=dist(z[j],s['z'],h[j],s['h'],cfg['phase']); W=np.exp(-d/cfg['bandwidth'])
        if cfg['kind']=='analog':
            # Sparse soft nearest neighbours of the *residual*, not raw WRF.
            k=min(cfg['neighbors'],W.shape[1]); ids=np.argpartition(d,k-1,axis=1)[:,:k]; v=np.take_along_axis(d,ids,axis=1); a=np.exp(-(v-v.min(1,keepdims=True))/cfg['bandwidth']); a/=a.sum(1,keepdims=True); W=np.zeros_like(d); np.put_along_axis(W,ids,a,axis=1)
        flat[j]+=cfg['strength']*(W.astype(np.float32)@s['coef'])
    out[...,0]=out[...,0].clip(0,100)
    if not np.isfinite(out).all():raise FloatingPointError('nonfinite')
    return out
