"""R14: cabezas físicas residuales y FiLM diario. Mismo contrato de Corrida12."""
import numpy as np
import torch
from torch import nn
from modelo import interp, grid
from modelo_r12 import Research12, Corrida12

class Research14(Research12):
    def __init__(self,cfg,st,S):
        super().__init__(cfg,st,S)
        self.wind_mode=cfg.get('wind_r14','none'); self.film_mode=cfg.get('film_r14',False)
        if self.wind_mode!='none':
            self.wind_head=nn.Conv2d(self.w,4 if self.wind_mode=='matrix' else 2,1)
            nn.init.zeros_(self.wind_head.weight); nn.init.zeros_(self.wind_head.bias)
            self.blocks.register_forward_hook(self._capture)
        if self.film_mode:
            assert cfg.get('day_r6'), 'FiLM requiere contexto diario'
            self.film=nn.Sequential(nn.Linear(8*self.C,self.w*2),nn.GELU(),nn.Linear(self.w*2,self.w*2))
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
            self.blocks.register_forward_pre_hook(self._modulate)
    def _capture(self,m,i,o): self.latent=o
    def _modulate(self,m,inputs):
        x=inputs[0]; g,b=self.day_mod.chunk(2,dim=1)
        return (x*(1+.5*torch.tanh(g)[:,:,None,None])+b[:,:,None,None],)
    def forward(self,lo,hh,hi):
        if self.film_mode:
            seq=lo.reshape(len(lo),self.L,self.C,17,13)[:,:8]
            # Missing slots: zeros for weather, keep explicit availability flag.
            mask=seq[:,:,-1:]; seq=torch.cat((seq[:,:,:-1]*mask,mask),2)
            self.day_mod=self.film(seq.mean((-2,-1)).flatten(1))
        if self.wind_mode!='none':
            uv=hi[:,-4:-2].float(); invscale=hi[:,-2:].float(); hi=hi[:,:-4]
        p=super().forward(lo,hh,hi)
        if self.wind_mode!='none':
            m=.75*torch.tanh(self.wind_head(self.latent).float()); u,v=uv[:,0],uv[:,1]
            if self.wind_mode=='matrix': du=m[:,0]*u+m[:,1]*v; dv=m[:,2]*u+m[:,3]*v
            else: # complex multiplication: isotropic acceleration and rotation
                du=m[:,0]*u-m[:,1]*v; dv=m[:,1]*u+m[:,0]*v
            d=torch.stack((du,dv),1)*invscale
            p=torch.cat((p[...,:2],.5*p[...,2:].float()+d.permute(0,2,3,1)),dim=-1)
            self.latent=None
        return p

def build(cfg,st,S):return Research14(cfg,st,S)

def wind_extra(X,st,scale):
    uv=interp(np.asarray(X,dtype=np.float32),grid(st))[...,2:]
    inv=np.broadcast_to((1/np.maximum(np.asarray(scale,dtype=np.float32)[2:],1e-6)),uv.shape)
    return np.concatenate([uv,inv],axis=-1).astype(np.float32)

class Corrida14(Corrida12):
    @staticmethod
    def _build(cfg,st,S):return build(cfg,st,S)
    def _hi_extra(self,X):
        e=super()._hi_extra(X)
        if self.cfg.get('wind_r14','none')!='none':e=e+[wind_extra(X,self.st,self.s['scale'])]
        return e
