"""Extensiones experimentales: inferencia compatible con stats del repositorio original."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import modelo as old

class ConvLSTM(nn.Module):
    def __init__(self, channels, hidden=32):
        super().__init__(); self.hidden=hidden
        self.gates=nn.Conv2d(channels+hidden,4*hidden,3,padding=1)
    def forward(self, seq):
        h=seq.new_zeros(seq.shape[0],self.hidden,*seq.shape[-2:]); c=torch.zeros_like(h)
        for x in seq.unbind(1):
            i,f,o,g=self.gates(torch.cat([x,h],1)).chunk(4,1)
            c=f.sigmoid()*c+i.sigmoid()*g.tanh(); h=o.sigmoid()*c.tanh()
        return h

class WindowBlock(nn.Module):
    """Atención local con ventanas desplazadas sin wrap circular; no es implementación oficial Swin."""
    def __init__(self,d,shift=0,win=5):
        super().__init__(); self.win=win; self.shift=shift
        self.norm=nn.LayerNorm(d); self.attn=nn.MultiheadAttention(d,4,batch_first=True)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.pos=nn.Parameter(torch.zeros(1,win*win,d))
    def forward(self,x):
        b,c,h,w=x.shape; k=self.win; s=self.shift
        ph=(-(h+s))%k; pw=(-(w+s))%k
        y=F.pad(x,(s,pw,s,ph)); H,W=y.shape[-2:]
        def split(z): return z.reshape(b,z.shape[1],H//k,k,W//k,k).permute(0,2,4,3,5,1).reshape(-1,k*k,z.shape[1])
        a=split(y); valid=split(F.pad(torch.ones((b,1,h,w),device=x.device),(s,pw,s,ph))).squeeze(-1).bool()
        z=self.norm(a+self.pos.to(a.dtype)); a=a+self.attn(z,z,z,key_padding_mask=~valid,need_weights=False)[0]; a=a+self.ff(a)
        a=a.reshape(b,H//k,W//k,k,k,c).permute(0,5,1,3,2,4).reshape(b,c,H,W)
        return a[:,:,s:s+h,s:s+w]

class Extended(nn.Module):
    def __init__(self,cfg,st,S):
        super().__init__(); self.cfg=cfg
        dummy=np.broadcast_to(np.float32([50,280,0,0]),(1,17,13,4)).copy()
        self.nc=old.coarse_feats(dummy,['2024010100'],cfg['feats']).shape[-1]
        self.nl=len(cfg['lags'])+int(cfg.get('init',False)); self.recurrent=cfg.get('convlstm',False)
        self.net=old.build(cfg,st,S)
        if self.recurrent:
            assert not cfg.get('tattn'); self.rnn=ConvLSTM(self.nc)
            nh=26 if cfg.get('hour_onehot') else 2
            self.net.enc[0]=nn.Conv2d(32+nh,cfg['width'],3,padding=1)
        if cfg.get('swin'):
            assert not cfg.get('tattn')
            # Aplicar atención en grilla gruesa tras proyección convolucional.
            self.net.enc.add_module('window0',WindowBlock(cfg['width']))
            self.net.enc.add_module('window1',WindowBlock(cfg['width'],shift=2))
    def forward(self,lo,hh,hi):
        if self.recurrent: lo=self.rnn(lo.reshape(len(lo),self.nl,self.nc,17,13))
        return self.net(lo,hh,hi)

def build(cfg,st,S):
    return Extended(cfg,st,S) if cfg.get('convlstm') or cfg.get('swin') else old.build(cfg,st,S)

class Corrida(old.Corrida):
    def __init__(self,carpeta,st=None,dev=None):
        carpeta=Path(carpeta); self.cfg=json.loads((carpeta/'args.json').read_text()); self.st=dict(st if st is not None else np.load(old.ROOT/'data/static.npz')); self.s=dict(np.load(carpeta/'stats.npz'))
        self.dev=dev or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.net=build(self.cfg,self.st,self.s['static']).to(self.dev)
        self.net.load_state_dict(torch.load(carpeta/'model.pt',map_location=self.dev,weights_only=True)); self.net.eval()
