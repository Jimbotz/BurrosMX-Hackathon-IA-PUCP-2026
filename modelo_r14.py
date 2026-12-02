"""R14: cabezas físicas residuales y FiLM diario. Mismo contrato de Corrida12."""
import numpy as np
import torch
from torch import nn
from modelo import interp, grid
from modelo_r12 import Research12, Corrida12
from modelo_r19 import FlowTerrain
from modelo_r20 import decode_humidity, humidity_extra
from modelo_r22 import ScaleHeads
from modelo_r25 import WeatherContext
from modelo_r28 import grouped_warp
from modelo_r31 import solar_exposure

class Research14(Research12):
    def __init__(self,cfg,st,S):
        super().__init__(cfg,st,S)
        self.wind_mode=cfg.get('wind_r14','none'); self.film_mode=cfg.get('film_r14',False)
        self.terrain_flow = cfg.get('terrain_flow', 'none')
        self.humidity_vapor = cfg.get('humidity_vapor', False)
        if cfg.get('scale_heads'):
            assert self.kind == 'warp'
            self.out = ScaleHeads(self.w, cfg['scale_heads'] == 'split')
        if cfg.get('weather_context'):
            self.enc.append(WeatherContext(self.w, cfg['weather_context'] == 'global'))
        if cfg.get('solar_exposure'):
            assert self.kind == 'warp' and self.terrain_flow == 'none' and not self.humidity_vapor
            self.stem = nn.Conv2d(self.stem.in_channels + 2, self.w, 1)
            self.flow[0] = nn.Conv2d(self.flow[0].in_channels + 2, self.w, 3, padding=1)
        self.warp_groups = cfg.get('warp_groups', 1)
        if self.warp_groups > 1:
            assert self.kind == 'warp' and self.w % self.warp_groups == 0
            last = self.flow[-1]
            self.flow[-1] = nn.Conv2d(last.in_channels, 2 * self.warp_groups, 3, padding=1)
            nn.init.zeros_(self.flow[-1].weight)
            nn.init.zeros_(self.flow[-1].bias)
        assert not self.humidity_vapor or (self.terrain_flow == 'none' and self.wind_mode == 'none')
        if self.terrain_flow != 'none':
            assert self.wind_mode == 'none'
            self.flow_head = FlowTerrain(self.w, st, self.terrain_flow == 'aligned')
            self.blocks.register_forward_hook(self._capture)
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
    def _warp_features(self, coarse, coordinates, features):
        if self.warp_groups == 1:
            return super()._warp_features(coarse, coordinates, features)
        return grouped_warp(coarse, coordinates, self.flow(features))

    def _modulate(self,m,inputs):
        x=inputs[0]; g,b=self.day_mod.chunk(2,dim=1)
        return (x*(1+.5*torch.tanh(g)[:,:,None,None])+b[:,:,None,None],)
    def forward(self,lo,hh,hi):
        if self.film_mode:
            seq=lo.reshape(len(lo),self.L,self.C,17,13)[:,:8]
            # Missing slots: zeros for weather, keep explicit availability flag.
            mask=seq[:,:,-1:]; seq=torch.cat((seq[:,:,:-1]*mask,mask),2)
            self.day_mod=self.film(seq.mean((-2,-1)).flatten(1))
        if self.wind_mode!='none' or self.terrain_flow != 'none':
            uv=hi[:,-4:-2].float(); invscale=hi[:,-2:].float(); hi=hi[:,:-4]
        if self.humidity_vapor:
            thermodynamics = hi[:, -4:].float().movedim(1, -1)
            hi = hi[:, :-4]
        p=super().forward(lo,hh,hi)
        if self.wind_mode!='none':
            m=.75*torch.tanh(self.wind_head(self.latent).float()); u,v=uv[:,0],uv[:,1]
            if self.wind_mode=='matrix': du=m[:,0]*u+m[:,1]*v; dv=m[:,2]*u+m[:,3]*v
            else: # complex multiplication: isotropic acceleration and rotation
                du=m[:,0]*u-m[:,1]*v; dv=m[:,1]*u+m[:,0]*v
            d=torch.stack((du,dv),1)*invscale
            p=torch.cat((p[...,:2],.5*p[...,2:].float()+d.permute(0,2,3,1)),dim=-1)
            self.latent=None
        if self.terrain_flow != 'none':
            delta = self.flow_head(self.latent, uv) * invscale
            p = torch.cat((p[..., :2], p[..., 2:].float() + delta.movedim(1, -1)), dim=-1)
            self.latent = None
        if self.humidity_vapor:
            p = decode_humidity(p, thermodynamics[..., :2], thermodynamics[..., 2:])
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
        if self.cfg.get('wind_r14','none')!='none' or self.cfg.get('terrain_flow','none')!='none':
            e=e+[wind_extra(X,self.st,self.s['scale'])]
        return e

    def _hi_base_extra(self, base):
        return [humidity_extra(base, self.s['scale'])] if self.cfg.get('humidity_vapor') else []

    def _hi_time_extra(self, times):
        method = self.cfg.get('solar_exposure')
        return [solar_exposure(times, self.st, method == 'terrain')] if method else []
