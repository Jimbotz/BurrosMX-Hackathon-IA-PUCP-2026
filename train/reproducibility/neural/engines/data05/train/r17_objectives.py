"""Training-only robustness objectives. No test inputs or inference changes."""
import numpy as np
import torch


def weights_from_train(X, times, fit, mode='none', half_life=45.0):
    fit=np.asarray(fit,dtype=bool)
    if not fit.any(): raise ValueError('Empty training split')
    X=np.asarray(X); times=np.asarray(times,dtype='datetime64[h]')
    w=np.ones(len(X),np.float32); info={'mode':mode,'fit_rows':int(fit.sum())}
    if mode=='group':
        uv=X[:,6:11,4:9,2:4].mean((1,2)); speed=np.linalg.norm(uv,axis=1)
        q=float(np.quantile(speed[fit],2/3)); g=2*(speed>q).astype(int)+(uv[:,0]<0)
        counts=np.bincount(g[fit],minlength=4); freq=(counts+1)/(counts.sum()+4)
        # Halfway between empirical and equal group mass; cap before normalizing.
        ratios=np.clip(.5+.5/(4*freq),.5,2.5)
        w[fit]=ratios[g[fit]]; info.update(threshold=q,counts=counts.tolist(),ratios=ratios.tolist())
    elif mode=='recent':
        age=(times[fit].max()-times[fit]).astype('timedelta64[h]').astype(float)/24
        w[fit]=np.clip(np.exp2(-age/half_life),.25,1.0); info['half_life_days']=half_life
    elif mode!='none': raise ValueError(mode)
    w[fit]/=w[fit].mean()
    info.update(weight_min=float(w[fit].min()),weight_max=float(w[fit].max()),weight_mean=float(w[fit].mean()))
    return w,info


def speed_loss(pred, target, base, scale, weight):
    """Same physical targets as component loss; smooth magnitude at zero."""
    p=base[...,2:]+pred[...,2:]*scale[2:]
    y=base[...,2:]+target[...,2:]*scale[2:]
    sp=(p.square().sum(-1)+1e-6).sqrt(); sy=(y.square().sum(-1)+1e-6).sqrt()
    return (((sp-sy).square()*weight[...,0]).mean()+1e-8).sqrt()/((2.6776+2.0876)/2)
