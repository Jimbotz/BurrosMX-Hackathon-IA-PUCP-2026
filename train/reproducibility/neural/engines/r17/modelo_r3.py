"""Transformación Td y características de dinámica/topografía. No utiliza datos externos."""
from pathlib import Path
import numpy as np
import torch
import modelo as old
from modelo_noche import Corrida

def to_dew(y):
    q=np.asarray(y,dtype=np.float32).copy(); tc=q[...,1]-273.15
    a=np.log(np.clip(q[...,0],.1,100)/100)+17.67*tc/(tc+243.5)
    q[...,0]=243.5*a/(17.67-a)+273.15
    return q

def from_dew(y):
    q=np.asarray(y,dtype=np.float32).copy(); td=np.clip(q[...,0]-273.15,-100,80); t=np.clip(q[...,1]-273.15,-100,80)
    q[...,0]=np.clip(100*np.exp(np.clip(17.67*td/(td+243.5)-17.67*t/(t+243.5),-30,5)),0,100)
    return q

def from_dew_torch(y):
    td=(y[...,0]-273.15).clamp(-100,80); t=(y[...,1]-273.15).clamp(-100,80)
    rh=(100*torch.exp((17.67*td/(td+243.5)-17.67*t/(t+243.5)).clamp(-30,5))).clamp(0,100)
    return torch.cat([rh.unsqueeze(-1),y[...,1:]],dim=-1)

def physics_features(X,t,st,curr):
    """Gradientes por km sobre grilla GFS, interpolados; proyección del flujo sobre pendiente WRF."""
    dy=np.gradient(X,axis=1)/((float(st['gfs_lats'][-1])-float(st['gfs_lats'][0]))/16*111.2)
    dx=np.gradient(X,axis=2)/((float(st['gfs_lons'][-1])-float(st['gfs_lons'][0]))/12*111.2*np.cos(np.deg2rad(np.mean(st['gfs_lats']))))
    u,v=X[...,2],X[...,3]
    adv=-(u[...,None]*dx+v[...,None]*dy)
    g=np.concatenate([dx,dy,adv,(dx[...,2]+dy[...,3])[...,None],(dx[...,3]-dy[...,2])[...,None]],axis=-1).astype(np.float32)
    fine=old.interp(g,old.grid(st))
    sy,sx=np.gradient(st['dem'].astype(np.float32)); sy/=float(np.sign(st['wrf_lats'][-1]-st['wrf_lats'][0])); sx/=float(np.sign(st['wrf_lons'][-1]-st['wrf_lons'][0])); slope=np.hypot(sx,sy)+1e-3
    U,V=curr[...,2],curr[...,3]; along=(U*sx+V*sy)/slope; cross=(-U*sy+V*sx)/slope
    return np.concatenate([fine,along[...,None],cross[...,None],(along*slope/3000)[...,None]],axis=-1).astype(np.float32)

class DewCorrida(Corrida):
    def predecir(self,X,t,bs=8):
        c,s=self.cfg,self.s; t=np.asarray(t).astype(str)
        W=(old.windows(old.coarse_feats(X,t,c['feats']),t,c['lags'],c.get('init'))-s['mu_x'])/s['sd_x']
        lo=torch.tensor(W,dtype=torch.float32).permute(0,1,4,2,3).flatten(1,2); hh=torch.tensor(old.hour_feats(t,c.get('hour_onehot')))
        base=s['base'][old.hour(t)]+(to_dew(old.interp(X,old.grid(self.st))) if c['base']=='interp' else 0)
        hi=torch.tensor((base-s['mu_y'])/s['sd_y'],dtype=torch.float32).permute(0,3,1,2); out=[]
        with torch.no_grad():
            for i in range(0,len(X),bs):out.append(self.net(lo[i:i+bs].to(self.dev),hh[i:i+bs].to(self.dev),hi[i:i+bs].to(self.dev)).float().cpu().numpy())
        return from_dew(base+np.concatenate(out)*s['scale'])
