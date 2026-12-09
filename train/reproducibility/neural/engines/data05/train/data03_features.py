"""DATA03: fit-only normalization ablations, same residual base as DATA01."""
import numpy as np
import pandas as pd
from torch import nn
from modelo import hour, windows
import data01_features as old

MODES=('space','hour','st15','st30','st60','stweighted45','strobust','dual','stcycle')
fit_base=old.fit_base
apply_base=old.apply_base

def fit_norm(C,t,fit,mode):
    if mode not in MODES: raise ValueError(mode)
    fit=np.asarray(fit,bool); t=np.asarray(t).astype(str)
    x=C[fit]; h=hour(t)[fit]; ts=pd.to_datetime(t[fit],format='%Y%m%d%H')
    if not len(x):raise ValueError('empty fit')
    mu=x.mean((0,1,2)); sd=x.std((0,1,2))+1e-6
    out={'mu_x':mu,'sd_x':sd}
    if mode in ('dual','stcycle'):
        return old.fit_norm(C,t,fit,'spacetime')
    if mode in ('st15','st30','st60'):
        keep=np.asarray(ts>=ts.max()-pd.Timedelta(days=int(mode[2:]))+pd.Timedelta(hours=1))
        x=x[keep];h=h[keep];ts=ts[keep]
    w=np.ones(len(x),np.float64)
    if mode=='stweighted45':
        age=np.asarray((ts.max()-ts)/pd.Timedelta(days=1));w=np.maximum(.25,2**(-age/45));w/=w.mean()
    z=x.astype(np.float64); w4=w[:,None,None,None]
    m0=(z*w4).sum(0)/w.sum();e0=(z*z*w4).sum(0)/w.sum();floor=(.1*sd)**2
    if mode=='space':
        mm=np.broadcast_to(m0,(24,*m0.shape));ss=np.broadcast_to(np.sqrt(np.maximum(e0-m0*m0,floor)),mm.shape)
    else:
        mm=[];ss=[]
        if mode=='strobust':
            q0=np.quantile(z,[.25,.5,.75],axis=0)
        for k in range(24):
            a=z[h==k];wk=w[h==k];n=wk.sum()
            if mode=='hour':
                # Shrink hourly moments toward global moments, using eight equivalent hourly maps.
                p0=m0.mean((0,1));p2=e0.mean((0,1))
                m=((a.mean((1,2))*wk[:,None]).sum(0)+8*p0)/(n+8)
                e=(((a*a).mean((1,2))*wk[:,None]).sum(0)+8*p2)/(n+8)
                m=np.broadcast_to(m,m0.shape);s=np.broadcast_to(np.sqrt(np.maximum(e-m[0,0]**2,floor)),m0.shape)
            elif mode=='strobust':
                q=(len(a)*np.quantile(a,[.25,.5,.75],axis=0)+8*q0)/(len(a)+8) if len(a) else q0
                m=q[1];s=np.maximum((q[2]-q[0])/1.349,.1*sd)
            else:
                wa=wk[:,None,None,None];m=((a*wa).sum(0)+8*m0)/(n+8);e=((a*a*wa).sum(0)+8*e0)/(n+8);s=np.sqrt(np.maximum(e-m*m,floor))
            mm.append(m);ss.append(s)
    out.update(norm_mu=np.asarray(mm,np.float32),norm_sd=np.asarray(ss,np.float32))
    if not all(np.isfinite(v).all() for v in out.values()) or not (out['norm_sd']>0).all():raise ValueError('invalid norm')
    return out

def context(C,t,cfg,s):
    t=np.asarray(t).astype(str);mode=cfg['data01'];Z=(C-s['norm_mu'][hour(t)])/s['norm_sd'][hour(t)]
    if mode=='dual':
        Z=np.concatenate(((C-s['mu_x'])/s['sd_x'],Z),-1)
    if mode=='stcycle':
        return old.context(Z,t,{**cfg,'data01':'cycle'},{'mu_x':np.zeros(Z.shape[-1],np.float32),'sd_x':np.ones(Z.shape[-1],np.float32)})
    return windows(Z,t,cfg['lags'],cfg['init']).astype(np.float32)

def build(cfg,st,S):
    model=old.build(cfg,st,S)
    if cfg['data01']=='dual':
        model.C*=2; conv=model.enc[0]; model.enc[0]=nn.Conv2d(model.L*model.C,conv.out_channels,3,padding=1)
    return model
