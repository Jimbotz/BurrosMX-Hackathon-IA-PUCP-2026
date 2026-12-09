"""Grafo direccional condicionado por campo base normalizado y estado latente."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import modelo as old
import modelo_noche as night
import modelo_r4 as r4

class DynamicGraph(nn.Module):
    def __init__(self,c,dem,step=1):
        super().__init__(); h,w=dem.shape; yy,xx=np.indices((h,w)); ids=[]; logp=[]; dirs=[]; dz=[]
        for dy,dx in [(-step,0),(step,0),(0,-step),(0,step),(-step,-step),(-step,step),(step,-step),(step,step)]:
            y=yy+dy; x=xx+dx; ok=(y>=0)&(y<h)&(x>=0)&(x<w); y=y.clip(0,h-1); x=x.clip(0,w-1); d=np.hypot(dy,dx)
            ids.append((y*w+x).ravel()); dirs.append((dx/d,dy/d)); delta=dem[y,x]-dem; dz.append(np.clip(delta/600,-4,4)); logp.append(np.where(ok,-np.abs(delta)/600-np.log(d),-1e4))
        self.register_buffer('ids',torch.tensor(np.array(ids),dtype=torch.long),persistent=False)
        self.register_buffer('logp',torch.tensor(np.array(logp),dtype=torch.float32)[None],persistent=False)
        self.register_buffer('dirs',torch.tensor(dirs,dtype=torch.float32),persistent=False)
        self.register_buffer('dz',torch.tensor(np.array(dz),dtype=torch.float32)[None],persistent=False)
        self.gate=nn.Conv2d(c+4,8,1); self.mix=nn.Conv2d(c*3,c,1); self.flow=nn.Parameter(torch.tensor(.25)); self.slope=nn.Parameter(torch.tensor(0.))
    def forward(self,x,hi):
        z=x.flatten(2); base=hi.float(); uv=base[:,2:4]; uv=uv/(uv.square().sum(1,keepdim=True)+1).sqrt()
        # Row increases north, col east. Negative dot favors upstream for positive flow;
        # hi is standardized base, not a raw physical wind vector. Gate learns deviations.
        directional=-torch.einsum('bcij,kc->bkij',uv,self.dirs).clamp(-1,1)
        logits=self.gate(torch.cat([x,hi.to(x.dtype)],1)).float()+self.logp.reshape(1,8,*x.shape[-2:])+self.flow.clamp(-2,2)*directional+self.slope.clamp(-2,2)*self.dz.reshape(1,8,*x.shape[-2:])
        weights=logits.softmax(1).flatten(2); stat=self.logp.softmax(1).flatten(2)
        a=torch.zeros_like(z); b=torch.zeros_like(z)
        for j in range(8):
            v=z.index_select(2,self.ids[j]); a=a+v*weights[:,j,None].to(v.dtype); b=b+v*stat[:,j,None].to(v.dtype)
        return self.mix(torch.cat([x,(a-z).reshape_as(x),(b-z).reshape_as(x)],1))

class DynamicMixer(nn.Module):
    def __init__(self,c,dem,i,drop):
        super().__init__(); self.op=DynamicGraph(c,dem,1+i%2); self.local=nn.Conv2d(c,c,3,padding=1); self.norm=nn.GroupNorm(8,c); self.drop=nn.Dropout2d(drop)
    def forward(self,x,hi):return x+self.drop(F.gelu(self.norm(self.op(x,hi)+self.local(x))))

class Net(r4.Net):
    def __init__(self,cfg,st,S):
        super().__init__(cfg,st,S); c=cfg['width']; mode=cfg['arch_r4']; self.layers=nn.ModuleList([r4.Mixer(c,st['dem'],'fno',i,cfg['modes_r4'],cfg['drop']) if mode=='dynhybrid' and i%2==0 else DynamicMixer(c,st['dem'],i,cfg['drop']) for i in range(cfg['depth_r4'])])
    def forward(self,lo,hh,hi):
        b=len(lo)
        if self.rnn:lo=self.rnn(lo.reshape(b,self.nl,self.nc,17,13))
        x=F.grid_sample(self.enc(lo),self.G.expand(b,-1,-1,-1),align_corners=True)
        x=self.lift(torch.cat([x,hi,self.S.expand(b,-1,-1,-1),hh[:,:,None,None].expand(-1,-1,70,35)],1))
        for layer in self.layers:x=layer(x,hi) if isinstance(layer,DynamicMixer) else layer(x)
        y=self.out(x)
        if hasattr(self,'heads'):
            h=hh[:,2:].argmax(1); g=torch.where(h==0,0,torch.where(h<12,1,2)); y=y+sum(head(x)*(g==j)[:,None,None,None] for j,head in enumerate(self.heads))
        return y.permute(0,2,3,1)

def build(cfg,st,S):
    return Net(cfg,st,S) if cfg.get('arch_r4') in ('dynamic','dynhybrid') else night.build(cfg,st,S)

class Corrida(old.Corrida):
    def __init__(self,folder,st=None,dev=None):
        folder=Path(folder);self.cfg=json.loads((folder/'args.json').read_text());self.st=dict(st if st is not None else np.load(old.ROOT/'data/static.npz'));self.s=dict(np.load(folder/'stats.npz'));self.dev=dev or ('cuda' if torch.cuda.is_available() else 'cpu');self.net=build(self.cfg,self.st,self.s['static']).to(self.dev);self.net.load_state_dict(torch.load(folder/'model.pt',map_location=self.dev,weights_only=True));self.net.eval()
