"""Fit invariance, feature dimensions, supervised and masked SSL gradients."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from torch import nn
from modelo import coarse_feats,static_feats,hour_feats
from data03_features import MODES,fit_norm,context,build
from data01_features import fit_norm as norm01,context as ctx01
from r15_objectives import masked_loss

def main():
    torch.set_num_threads(2)
    with np.load(ROOT/'data/train.npz') as d:X=d['X'];t=d['times'].astype(str)
    with np.load(ROOT/'data/static.npz') as d:st=dict(d)
    ts=pd.to_datetime(t,format='%Y%m%d%H');fit=np.asarray(ts<pd.Timestamp('2024-05-15'))
    assert fit.any() and (~fit).any()
    C=coarse_feats(X,t,['vap','daily','wind']);C2=C.copy();C2[~fit]+=1234;S=static_feats(st['dem'],True)
    cfg=dict(arch_r6='warp',width=16,feats=['vap','daily','wind'],lags=[-3,-2,-1,0,1,2,3],init=True,hour_onehot=True,scale_heads=True,deep_r12='',wind_r14='none')
    for mode in MODES:
        cfg['data01']=mode;s=fit_norm(C,t,fit,mode);s2=fit_norm(C2,t,fit,mode)
        assert all(np.array_equal(s[k],s2[k]) for k in s),mode
        cs,tt=C[:32],t[:32];W=context(cs,tt,cfg,s);assert np.isfinite(W).all()
        assert W.shape==(32,8,17,13,C.shape[-1]*(2 if mode=='dual' else 1))
        if mode=='dual':
            n=C.shape[-1];ref=norm01(C,t,fit,'spacetime');assert np.array_equal(W[...,n:],ctx01(cs,tt,{**cfg,'data01':'spacetime'},ref))
        for family in ('warp','moe'):
            cfg.update(arch_r6=family,scale_heads=family=='warp',deep_r12='unet' if family=='moe' else '')
            m=build(cfg,st,S);lo=torch.tensor(W[:1]).permute(0,1,4,2,3).flatten(1,2);hh=torch.tensor(hour_feats(tt[:1],True));hi=torch.zeros(1,4,70,35)
            pred=m(lo,hh,hi);assert pred.shape==(1,70,35,4) and torch.isfinite(pred).all();pred.square().mean().backward()
            if family=='warp':
                decoder=nn.Conv2d(m.w,m.L*4,1);loss=masked_loss(m.enc,decoder,lo,m.L,m.C);assert torch.isfinite(loss);loss.backward()
        print(mode,'OK',flush=True)
    print('DATA03 OK: 9 representaciones, 18 modelos y SSL.',flush=True)
if __name__=='__main__':main()
