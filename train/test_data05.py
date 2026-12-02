"""CPU smoke tests, not a predictive performance benchmark."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np, torch
from torch import nn
from modelo import coarse_feats,static_feats,hour_feats
from data05_features import fit_norm,context,build
from data05_objectives import pcgrad,task_losses
from r15_objectives import masked_loss
from ronda_data05 import config,PILOT,TEMP

def main():
    torch.set_num_threads(2)
    # Non-conflicting gradients must equal the gradient of the mean loss.
    p=nn.Parameter(torch.tensor([1.,2.]));pcgrad((p.sum(),2*p.sum()),[p]);assert torch.allclose(p.grad,torch.tensor([1.5,1.5]))
    # Conflict: g1=(1,0), g2=(-1,1); symmetric projections -> (.25,.75).
    pcgrad((p[0],-p[0]+p[1]),[p]);assert torch.allclose(p.grad,torch.tensor([.25,.75]))
    with np.load(ROOT/'data/train.npz') as d:X=d['X'][:240];t=d['times'][:240].astype(str)
    with np.load(ROOT/'data/static.npz') as d:st=dict(d)
    fit=np.arange(len(t))<len(t)-48; C=coarse_feats(X,t,['vap','daily','wind']);C2=C.copy();C2[~fit]+=1234;S=static_feats(st['dem'],True)
    cfg=dict(arch_r6='warp',width=16,feats=['vap','daily','wind'],lags=[-3,-2,-1,0,1,2,3],init=True,hour_onehot=True,scale_heads=True,deep_r12='',wind_r14='none')
    for mode in ('spacetime','stweighted45','dual'):
        s=fit_norm(C,t,fit,mode);s2=fit_norm(C2,t,fit,mode);assert all(np.array_equal(s[k],s2[k]) for k in s)
        cfg['data01']=mode;W=context(C[:4],t[:4],cfg,s);assert np.isfinite(W).all()
        for branch in ([False,True] if mode=='dual' else [False]):
            cfg['dual_encoder']=branch;m=build(cfg,st,S);lo=torch.tensor(W[:2]).permute(0,1,4,2,3).flatten(1,2);hh=torch.tensor(hour_feats(t[:2],True));hi=torch.zeros(2,4,70,35)
            pred=m(lo,hh,hi);assert pred.shape==(2,70,35,4) and torch.isfinite(pred).all()
            y=torch.randn_like(pred);weight=torch.ones(2,1,1,1);scale=torch.tensor([10.,1.,2.,2.]);ref=torch.tensor([25.360,2.0652,2.6776,2.0876]);ls=task_losses(pred,y,weight,scale,ref,.2);stats=pcgrad(ls,m.parameters());assert torch.isfinite(stats).all() and all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
            decoder=nn.Conv2d(m.w,m.L*4,1);loss=masked_loss(m.enc,decoder,lo,m.L,m.C);assert torch.isfinite(loss);loss.backward()
        print(mode,'OK',flush=True)
    tasks=[config(v,0,f,8,4)[0] for v in PILOT for f in (2,1)]+[config(v,0,f,8,4)[0] for v in TEMP for f in (4,6)];assert len(tasks)==len(set(tasks))==34
    print('DATA05 OK: PCGrad, dual encoder, fit-only stats, SSL, 34 tareas.',flush=True)
if __name__=='__main__':main()
