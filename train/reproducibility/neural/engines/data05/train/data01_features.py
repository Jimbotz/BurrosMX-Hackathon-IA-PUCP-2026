"""DATA01: fit-only base and normalization; timestamp-aware GFS contexts."""
import numpy as np
import pandas as pd
from torch import nn
from modelo import hour, windows
from modelo_r14 import build as build14
from modelo_data01_scales import ScaleHeads

MODES=('control','ridge30','ridgeall','regime30','spacetime','cycle','maskdiff')

def region(X):
    m=X[:,6:11,4:9].mean((1,2),dtype=np.float64)
    return np.column_stack((m,np.hypot(m[:,2],m[:,3])))

def fit_base(X,I,Y,t,fit,end,mode,bias_days=14):
    h=hour(t); ts=pd.to_datetime(t,format='%Y%m%d%H'); fit=np.asarray(fit,bool)
    if not fit.any(): raise ValueError('empty fit')
    # Only fit labels enter the regression.
    D=Y[fit]-I[fit]; Xf=X[fit]; hf=h[fit]; tf=ts[fit]
    if mode not in ('ridge30','ridgeall','regime30'):
        m=np.asarray(tf>=end-pd.Timedelta(days=bias_days)) if bias_days else np.ones(len(D),bool)
        b=np.stack([D[m&(hf==k)].mean(0) if (m&(hf==k)).any() else D[hf==k].mean(0) for k in range(24)])
        return {'base':b,'base_kind':np.array('bias')}
    m=np.asarray(tf>=end-pd.Timedelta(days=30)) if mode!='ridgeall' else np.ones(len(D),bool)
    z=region(Xf); mu=z[m].mean(0); sd=np.maximum(z[m].std(0),1e-6); z=(z-mu)/sd
    if mode.startswith('ridge'):
        design=np.column_stack((np.ones(len(z)),z)); co=[]
        # Ridge penalty 8 in sum-of-squares units; intercept unpenalized.
        reg=np.diag([0.,8.,8.,8.,8.,8.])
        for k in range(24):
            ix=m&(hf==k)
            if ix.sum()<6:ix=hf==k
            a=design[ix]; b=D[ix].reshape(ix.sum(),-1).astype(np.float64)
            if not len(a):raise ValueError('hour absent in fit')
            co.append(np.linalg.solve(a.T@a+reg,a.T@b).reshape(6,*D.shape[1:]))
        return {'base_kind':np.array('ridge'),'base_coef':np.stack(co).astype(np.float32),'region_mu':mu,'region_sd':sd}
    raw=region(Xf); q=np.quantile(raw[m,4],[1/3,2/3]); g=2*np.digitize(raw[:,4],q)+(raw[:,2]<0); b=[]
    for k in range(24):
        ix=m&(hf==k)
        if not ix.any():ix=hf==k
        mean=D[ix].mean(0); rows=[]
        for j in range(6):
            sel=ix&(g==j); rows.append((D[sel].sum(0)+8*mean)/(sel.sum()+8))
        b.append(rows)
    return {'base_kind':np.array('regime'),'base':np.asarray(b,np.float32),'region_q':q}

def apply_base(X,I,t,s):
    h=hour(t); kind=str(s['base_kind'])
    if kind=='bias':return (I+s['base'][h]).astype(np.float32)
    z=region(X)
    if kind=='regime':return (I+s['base'][h,2*np.digitize(z[:,4],s['region_q'])+(z[:,2]<0)]).astype(np.float32)
    z=np.column_stack((np.ones(len(z)),(z-s['region_mu'])/s['region_sd'])).astype(np.float32)
    out=I.copy()
    for k in range(24):
        sel=h==k;out[sel]+=np.einsum('nc,cijv->nijv',z[sel],s['base_coef'][k],optimize=True)
    return out

def fit_norm(C,t,fit,mode):
    x=C[fit]; h=hour(t)[fit]; mu=x.mean((0,1,2)); sd=x.std((0,1,2))+1e-6
    out={'mu_x':mu,'sd_x':sd}
    if mode=='spacetime':
        # Shrink moments toward per-cell fit climatology; variance floor uses global scale.
        m0=x.mean(0,dtype=np.float64); e0=np.mean(x.astype(np.float64)**2,0)
        mm=[]; ss=[]
        for k in range(24):
            a=x[h==k].astype(np.float64); n=len(a); m=(a.sum(0)+8*m0)/(n+8); e=((a*a).sum(0)+8*e0)/(n+8)
            mm.append(m);ss.append(np.sqrt(np.maximum(e-m*m,(.1*sd)**2)))
        out.update(norm_mu=np.asarray(mm,np.float32),norm_sd=np.asarray(ss,np.float32))
    return out

def context(C,t,cfg,s):
    mode=cfg['data01']; mu=s['mu_x'];sd=s['sd_x']; t=np.asarray(t).astype(str)
    if mode=='spacetime':return windows((C-s['norm_mu'][hour(t)])/s['norm_sd'][hour(t)],t,cfg['lags'],cfg['init'])
    if mode not in ('cycle','maskdiff'):return (windows(C,t,cfg['lags'],cfg['init'])-mu)/sd
    ts=pd.to_datetime(t,format='%Y%m%d%H'); lookup={k:i for i,k in enumerate(ts)}; first={}
    for i,k in enumerate(ts):first.setdefault(k.normalize(),i)
    ids=[];flags=[]
    for i,k in enumerate(ts):
        targets=[k+pd.Timedelta(hours=l) for l in cfg['lags']]+([k.normalize()] if cfg['init'] else [])
        row=[]; valid=[]
        for j,q in enumerate(targets):
            ok=q in lookup and (mode!='cycle' or q.normalize()==k.normalize())
            fallback=first[k.normalize()] if cfg['init'] and j==len(cfg['lags']) else i
            row.append(lookup[q] if ok else fallback);valid.append(ok)
        ids.append(row);flags.append(valid)
    W=(C[np.asarray(ids)]-mu)/sd
    if mode=='maskdiff':
        m=np.asarray(flags,dtype=np.float32)[:,:,None,None,None]; d=(W[...,:4]-(C[...,:4]-mu[:4])[:,None]/sd[:4])*m
        W=np.concatenate((W,d,np.broadcast_to(m,W.shape[:-1]+(1,))),axis=-1)
    return W.astype(np.float32)

def build(cfg,st,S):
    model=build14(cfg,st,S)
    if cfg['data01']=='maskdiff':
        model.C+=5
        old=model.enc[0];model.enc[0]=nn.Conv2d(model.L*model.C,old.out_channels,3,padding=1)
    if cfg['scale_heads']:
        assert model.kind=='warp';model.out=ScaleHeads(model.w,True)
    return model
