"""CPU test with real train/static data; no test file or teacher required."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from modelo import coarse_feats,grid,interp,hour,static_feats,hour_feats
from modelo_r6 import normalized_context
from data01_features import MODES,fit_base,apply_base,fit_norm,context,build
from r15_objectives import masked_loss
from torch import nn

def main():
    torch.set_num_threads(2);tr=np.load(ROOT/'data/train.npz');st=dict(np.load(ROOT/'data/static.npz'));X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str);ts=pd.to_datetime(t,format='%Y%m%d%H');end=pd.Timestamp('2024-05-16');fit=np.asarray(ts<end-pd.Timedelta(hours=24));I=interp(X,grid(st));C=coarse_feats(X,t,['vap','daily','wind']);sel=(ts>=end)&(ts<pd.Timestamp('2024-06-01'))&(hour(t)%3==0);ref=np.array([25.360,2.0652,2.6776,2.0876]);S=static_feats(st['dem'],True)
    Y2=Y.copy();Y2[~fit]+=1000;C2=C.copy();C2[~fit]+=1000
    cfg=dict(arch_r6='warp',width=16,feats=['vap','daily','wind'],lags=[-3,-2,-1,0,1,2,3],init=True,hour_onehot=True,scale_heads=True,deep_r12='',wind_r14='none')
    for mode in MODES:
        cfg['data01']=mode;s=fit_base(X,I,Y,t,fit,end,mode);s2=fit_base(X,I,Y2,t,fit,end,mode)
        assert all(np.array_equal(s[k],s2[k]) for k in s),mode
        B=apply_base(X,I,t,s);assert B.shape==Y.shape and np.isfinite(B).all();rm=np.sqrt(np.mean((B[sel]-Y[sel])**2,axis=(0,1,2),dtype=np.float64));print(mode,'base F2',float(1-(rm/ref).mean()),flush=True)
        ns=fit_norm(C,t,fit,mode);ns2=fit_norm(C2,t,fit,mode);assert all(np.array_equal(ns[k],ns2[k]) for k in ns)
        cs,tt=C[:32],t[:32];W=context(cs,tt,cfg,ns);assert np.isfinite(W).all()
        if mode=='control':assert np.array_equal(W,normalized_context(cs,tt,cfg,ns['mu_x'],ns['sd_x']))
        if mode=='maskdiff':assert W.shape[-1]==C.shape[-1]+5 and np.isin(W[...,-1],[0,1]).all()
        for family in ('warp','moe'):
            cfg.update(arch_r6=family,scale_heads=family=='warp',deep_r12='unet' if family=='moe' else '')
            model=build(cfg,st,S);lo=torch.tensor(W[:1]).permute(0,1,4,2,3).flatten(1,2);hh=torch.tensor(hour_feats(tt[:1],True));hi=torch.zeros(1,4,70,35);pred=model(lo,hh,hi);assert pred.shape==(1,70,35,4) and torch.isfinite(pred).all();pred.square().mean().backward()
            if family=='warp':
                decoder=nn.Conv2d(model.w,model.L*4,1);loss=masked_loss(model.enc,decoder,lo,model.L,model.C);assert torch.isfinite(loss);loss.backward()
        del B
    print('DATA01 OK: 7 representaciones, etiquetas futuras invariantes, 14 modelos forward/backward y SSL.',flush=True)
if __name__=='__main__':main()
