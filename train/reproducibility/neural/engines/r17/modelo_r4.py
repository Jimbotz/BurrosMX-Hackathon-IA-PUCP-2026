"""FNO y GNN topográfica: mismas entradas y unidades de salida de exp_noche."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import modelo as old
from modelo_noche import ConvLSTM

class Spectral(nn.Module):
    def __init__(self,c,m=8):
        super().__init__(); self.m=m
        self.w=nn.Parameter(torch.randn(2,c,c,m,m,2)*(.5/c))
    def forward(self,x):
        # FFT en float32: CUDA half FFT exige dimensiones potencia de dos.
        with torch.autocast(device_type=x.device.type,enabled=False):
            a=F.pad(x.float(),(0,8,0,8),mode='replicate'); h,w=a.shape[-2:]; m=min(self.m,h//2,w//2+1)
            z=torch.fft.rfft2(a,norm='ortho'); q=torch.zeros_like(z)
            k=torch.view_as_complex(self.w.float().contiguous())
            q[:,:,:m,:m]=torch.einsum('bixy,ioxy->boxy',z[:,:,:m,:m],k[0,:,:,:m,:m])
            q[:,:,-m:,:m]=torch.einsum('bixy,ioxy->boxy',z[:,:,-m:,:m],k[1,:,:,:m,:m])
            y=torch.fft.irfft2(q,s=(h,w),norm='ortho')[...,:x.shape[-2],:x.shape[-1]]
        return y.to(x.dtype)

class Graph(nn.Module):
    """Message passing sobre aristas de 8 vecinos + saltos de 2 celdas. Dos agregadores.
    Sin wrap circular. La matriz de aristas es fija; la mezcla de mensajes es aprendida."""
    def __init__(self,c,dem,step=1):
        super().__init__(); h,w=dem.shape; yy,xx=np.indices((h,w)); ids=[]; ws=[]; ws_flat=[]
        for dy,dx in [(-step,0),(step,0),(0,-step),(0,step),(-step,-step),(-step,step),(step,-step),(step,step)]:
            y=yy+dy; x=xx+dx; valid=(y>=0)&(y<h)&(x>=0)&(x<w); y=y.clip(0,h-1); x=x.clip(0,w-1)
            ids.append((y*w+x).ravel()); flat=valid.astype(np.float32)/np.hypot(dy,dx)
            ws_flat.append(flat.ravel()); ws.append((flat*np.exp(-np.abs(dem[y,x]-dem)/450)).ravel())
        a=np.asarray(ws,np.float32); b=np.asarray(ws_flat,np.float32)
        a/=np.maximum(a.sum(0,keepdims=True),1e-8); b/=np.maximum(b.sum(0,keepdims=True),1e-8)
        self.register_buffer('ids',torch.tensor(np.asarray(ids),dtype=torch.long),persistent=False)
        self.register_buffer('w',torch.tensor(a),persistent=False); self.register_buffer('flat',torch.tensor(b),persistent=False)
        self.mix=nn.Conv2d(c*3,c,1)
    def forward(self,x):
        z=x.flatten(2); a=torch.zeros_like(z); b=torch.zeros_like(z)
        for j in range(self.ids.shape[0]):
            v=z.index_select(2,self.ids[j]); a=a+v*self.w[j].to(v.dtype); b=b+v*self.flat[j].to(v.dtype)
        return self.mix(torch.cat([x,(a-z).reshape_as(x),(b-z).reshape_as(x)],1))

class Mixer(nn.Module):
    def __init__(self,c,dem,kind,depth,m,drop):
        super().__init__(); self.op=Spectral(c,m) if kind=='fno' else Graph(c,dem,1+depth%2)
        self.local=nn.Conv2d(c,c,3,padding=1); self.norm=nn.GroupNorm(8,c); self.drop=nn.Dropout2d(drop)
    def forward(self,x): return x+self.drop(F.gelu(self.norm(self.op(x)+self.local(x))))

class Net(nn.Module):
    def __init__(self,cfg,st,S):
        super().__init__(); self.cfg=cfg; w=cfg['width']; self.nc=old.coarse_feats(np.broadcast_to(np.float32([50,280,0,0]),(1,17,13,4)).copy(),['2024010100'],cfg['feats']).shape[-1]; self.nl=len(cfg['lags'])+int(cfg.get('init',False)); nh=26 if cfg.get('hour_onehot') else 2
        self.rnn=ConvLSTM(self.nc) if cfg.get('convlstm') else None; cin=32 if self.rnn else self.nc*self.nl
        self.enc=nn.Sequential(nn.Conv2d(cin,w,3,padding=1),nn.GELU(),nn.Conv2d(w,w,3,padding=1),nn.GELU())
        self.register_buffer('G',old.grid(st),persistent=False); self.register_buffer('S',torch.as_tensor(S,dtype=torch.float32)[None],persistent=False)
        self.lift=nn.Conv2d(w+4+S.shape[0]+nh,w,1)
        arch=cfg['arch_r4']; self.layers=nn.Sequential(*[Mixer(w,st['dem'], 'fno' if arch=='fno' or arch=='hybrid' and i%2==0 else 'graph',i,cfg['modes_r4'],cfg['drop']) for i in range(cfg['depth_r4'])]); self.out=nn.Sequential(nn.Conv2d(w,w,3,padding=1),nn.GELU(),nn.Conv2d(w,4,1))
        if cfg.get('hour_heads_r4'):
            self.heads=nn.ModuleList([nn.Conv2d(w,4,1) for _ in range(3)])
    def forward(self,lo,hh,hi):
        b=len(lo)
        if self.rnn: lo=self.rnn(lo.reshape(b,self.nl,self.nc,17,13))
        x=F.grid_sample(self.enc(lo),self.G.expand(b,-1,-1,-1),align_corners=True); x=self.lift(torch.cat([x,hi,self.S.expand(b,-1,-1,-1),hh[:,:,None,None].expand(-1,-1,70,35)],1)); x=self.layers(x); y=self.out(x)
        if hasattr(self,'heads'):
            # hour_onehot obligatorio; 00 / 01-11 / 12-23 UTC; todos comparten backbone.
            hour=hh[:,2:].argmax(1); g=torch.where(hour==0,0,torch.where(hour<12,1,2)); y=y+sum(head(x)*(g==j)[:,None,None,None] for j,head in enumerate(self.heads))
        return y.permute(0,2,3,1)

def build(cfg,st,S): return Net(cfg,st,S)

class Corrida(old.Corrida):
    def __init__(self,carpeta,st=None,dev=None):
        carpeta=Path(carpeta); self.cfg=json.loads((carpeta/'args.json').read_text()); self.st=dict(st if st is not None else np.load(old.ROOT/'data/static.npz')); self.s=dict(np.load(carpeta/'stats.npz')); self.dev=dev or ('cuda' if torch.cuda.is_available() else 'cpu'); self.net=build(self.cfg,self.st,self.s['static']).to(self.dev); self.net.load_state_dict(torch.load(carpeta/'model.pt',map_location=self.dev,weights_only=True)); self.net.eval()
