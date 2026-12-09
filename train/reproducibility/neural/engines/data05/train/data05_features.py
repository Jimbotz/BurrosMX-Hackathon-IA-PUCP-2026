"""DATA05: keep existing normalization, optional split dual encoder."""
import torch
from torch import nn
import data01_features as d1
import data03_features as d3
MODES=('spacetime','stweighted45','dual')
fit_base=d1.fit_base
apply_base=d1.apply_base

def fit_norm(C,t,fit,mode):
    return d1.fit_norm(C,t,fit,mode) if mode=='spacetime' else d3.fit_norm(C,t,fit,mode)

def context(C,t,cfg,s):
    return d1.context(C,t,cfg,s) if cfg['data01']=='spacetime' else d3.context(C,t,cfg,s)

class DualEncoder(nn.Module):
    """Input is lag-major, each lag contains [global, anomaly]."""
    def __init__(self,L,C,w,tail):
        super().__init__(); assert C%2==0 and w%2==0
        self.L=L;self.C=C
        self.global_enc=nn.Sequential(nn.Conv2d(L*C//2,w//2,3,padding=1),nn.GELU())
        self.local_enc=nn.Sequential(nn.Conv2d(L*C//2,w//2,3,padding=1),nn.GELU())
        self.mix=nn.Sequential(nn.Conv2d(w,w,1),nn.GELU(),*tail)
    def forward(self,x):
        b,_,h,w=x.shape;z=x.reshape(b,self.L,self.C,h,w)
        g=z[:,:,:self.C//2].reshape(b,-1,h,w);a=z[:,:,self.C//2:].reshape(b,-1,h,w)
        return self.mix(torch.cat((self.global_enc(g),self.local_enc(a)),1))

def build(cfg,st,S):
    m=d1.build(cfg,st,S) if cfg['data01']=='spacetime' else d3.build(cfg,st,S)
    if cfg.get('dual_encoder'):
        if cfg['data01']!='dual' or m.kind!='warp':raise ValueError('dual_encoder requires Warp dual')
        m.enc=DualEncoder(m.L,m.C,m.w,list(m.enc.children())[2:])
    return m
