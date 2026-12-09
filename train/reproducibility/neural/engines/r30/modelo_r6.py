"""New research families, same physical-output contract as R1-R5."""
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from modelo import coarse_feats, windows, grid, hour


def context(C,t,cfg):
    if not cfg.get('day_r6'): return windows(C,t,cfg['lags'],cfg.get('init',False))
    # 8 fixed UTC slots plus the target hour. Missing slots carry an explicit flag.
    t=np.asarray(t).astype(str); lookup={s:i for i,s in enumerate(t)}
    idx=np.array([[lookup.get(s[:8]+f'{h:02d}',-1) for h in range(0,24,3)]+[i] for i,s in enumerate(t)])
    present=idx>=0; idx=np.where(present,idx,np.arange(len(t))[:,None]); w=C[idx]
    flag=np.broadcast_to(present[:,:,None,None,None],w.shape[:-1]+(1,)).astype(np.float32)
    return np.concatenate([w,flag],axis=-1)


def normalized_context(C,t,cfg,mu,sd):
    w=context(C,t,cfg)
    if cfg.get('day_r6'): w[...,:-1]=(w[...,:-1]-mu)/sd
    else: w=(w-mu)/sd
    return w

class Block(nn.Module):
    def __init__(self,w,d=1):
        super().__init__(); self.f=nn.Sequential(nn.GroupNorm(8,w),nn.Conv2d(w,w,3,padding=d,dilation=d),nn.GELU(),nn.Conv2d(w,w,3,padding=1))
    def forward(self,x):return x+self.f(x)

class ResearchNet(nn.Module):
    def __init__(self,cfg,st,S):
        super().__init__(); self.cfg=cfg; self.kind=cfg['arch_r6']; w=cfg['width']; self.w=w
        dummy=np.broadcast_to(np.float32([50,280,0,0]),(1,17,13,4)).copy(); nc=coarse_feats(dummy,['2024010100'],cfg['feats']).shape[-1]
        self.L=9 if cfg.get('day_r6') else len(cfg['lags'])+bool(cfg.get('init')); self.C=nc+bool(cfg.get('day_r6')); nh=26 if cfg.get('hour_onehot') else 2
        self.register_buffer('G',grid(st),persistent=False); coords=np.stack(np.meshgrid(np.linspace(-1,1,70),np.linspace(-1,1,35),indexing='ij')).astype(np.float32); self.register_buffer('S',torch.from_numpy(np.concatenate([S,coords],axis=0))[None],persistent=False)
        self.enc=nn.Sequential(nn.Conv2d(self.L*self.C,w,3,padding=1),nn.GELU(),Block(w)); self.cond=nn.Linear(nh,w)
        if self.kind=='day':
            self.token=nn.Linear(self.C,w); self.pos=nn.Parameter(torch.zeros(1,self.L,w)); self.temporal=nn.TransformerEncoder(nn.TransformerEncoderLayer(w,4,2*w,dropout=.05,batch_first=True,norm_first=True),num_layers=2); self.day_out=nn.Conv2d(w,w,3,padding=1)
        cin=w+4+self.S.shape[1]+nh
        self.stem=nn.Conv2d(cin,w,1); self.blocks=nn.Sequential(*[Block(w,d) for d in ([1,2,4,8,2,1] if self.kind=='dilated' else [1,2,1])]); self.out=nn.Conv2d(w,4,1)
        if self.kind=='operator':
            rank=cfg['rank_r6']; self.branch=nn.Sequential(nn.Flatten(),nn.Linear(w*4*3,w*2),nn.GELU(),nn.Linear(w*2,4*rank)); self.trunk=nn.Sequential(nn.Conv2d(self.S.shape[1],w,1),nn.GELU(),nn.Conv2d(w,4*rank,1)); self.rank=rank
        if self.kind=='warp':
            self.flow=nn.Sequential(nn.Conv2d(cin,w,3,padding=1),nn.GELU(),nn.Conv2d(w,2,3,padding=1)); nn.init.zeros_(self.flow[-1].weight);nn.init.zeros_(self.flow[-1].bias)
        if self.kind=='moe':
            self.experts=nn.ModuleList([nn.Sequential(Block(w,d),nn.Conv2d(w,4,1)) for d in (1,2,4,8)]); self.gate=nn.Conv2d(w,4,1)
        if self.kind=='pyramid':
            self.pyr=nn.ModuleList([nn.Sequential(nn.Conv2d(w,w,3,padding=1),nn.GELU(),Block(w)) for _ in (2,4,8)]); self.fuse=nn.Conv2d(w*4,w,1)
    def _warp_features(self, coarse, coordinates, features):
        shift = torch.tanh(self.flow(features)).permute(0, 2, 3, 1) * .20
        return F.grid_sample(coarse, (coordinates + shift).to(coarse.dtype), align_corners=True, padding_mode='border')

    def forward(self,lo,hh,hi):
        B=lo.shape[0]; H=hh[:,:,None,None]; fc=self.enc(lo)+self.cond(hh)[:,:,None,None]
        if self.kind=='day':
            q=lo.reshape(B,self.L,self.C,221).permute(0,3,1,2).reshape(B*221,self.L,self.C)
            q=self.temporal(self.token(q)+self.pos); fc=fc+self.day_out(q[:,-1].reshape(B,17,13,self.w).permute(0,3,1,2))
        G=self.G.expand(B,-1,-1,-1); f=F.grid_sample(fc,G.to(fc.dtype),align_corners=True); S=self.S.expand(B,-1,-1,-1).to(f.dtype); h=H.expand(-1,-1,70,35).to(f.dtype); inp=torch.cat([f,hi.to(f.dtype),S,h],1)
        if self.kind=='warp':
            # Learned sampling offsets in coarse-grid units, NOT a numerical WRF integration.
            fw = self._warp_features(fc, G, inp)
            inp = torch.cat([fw, hi.to(f.dtype), S, h], 1)
        z=self.blocks(self.stem(inp)); pred=self.out(z)
        if self.kind=='operator':
            a=self.branch(F.adaptive_avg_pool2d(fc,(4,3))).reshape(B,4,self.rank); b=self.trunk(S).reshape(B,4,self.rank,70,35); pred=pred+torch.einsum('bvr,bvrhw->bvhw',a,b)/self.rank**.5
        if self.kind=='moe':
            g=self.gate(z).softmax(1); pred=pred+sum(ex(z)*g[:,i:i+1] for i,ex in enumerate(self.experts))
        if self.kind=='pyramid':
            zz=[z]+[F.interpolate(m(F.avg_pool2d(z,k,ceil_mode=True)),size=z.shape[-2:],mode='bilinear',align_corners=False) for k,m in zip((2,4,8),self.pyr)]; pred=self.out(self.fuse(torch.cat(zz,1)))
        return pred.permute(0,2,3,1)

def build(cfg,st,S):return ResearchNet(cfg,st,S)
