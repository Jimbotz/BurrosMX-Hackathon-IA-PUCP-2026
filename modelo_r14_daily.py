"""Joint 24h WRF emulator: one UTC day, missing-slot mask, temporal convolution/GRU.
Output all hours together; no autoregressive WRF labels in inputs.
"""
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from modelo import grid,interp,hour,static_feats
from modelo_r6 import Block


def pack(X,t):
    t=np.asarray(t).astype(str); days,di=np.unique(np.array([s[:8] for s in t]),return_inverse=True); h=hour(t)
    if len(set(t))!=len(t):raise ValueError('Timestamps duplicados')
    A=np.zeros((len(days),24,*X.shape[1:]),np.float32);mask=np.zeros((len(days),24),bool);A[di,h]=X;mask[di,h]=True
    return A,mask,di,h

class Daily14(nn.Module):
    def __init__(self,st,S,w=24,kind='gru'):
        super().__init__();self.w=w;self.kind=kind
        self.register_buffer('G',grid(st),persistent=False);self.register_buffer('S',torch.from_numpy(S)[None],persistent=False)
        self.enc=nn.Sequential(nn.Conv2d(5,w,3,padding=1),nn.GELU(),Block(w))
        self.time=nn.Parameter(torch.randn(24,w)*.02)
        if kind=='gru':self.temporal=nn.GRU(w,w//2,batch_first=True,bidirectional=True)
        else:self.temporal=nn.Sequential(nn.Conv1d(w,w,5,padding=2),nn.GELU(),nn.Conv1d(w,w,5,padding=4,dilation=2))
        self.decoder=nn.Sequential(nn.Conv2d(w+4+S.shape[0],w,1),Block(w),Block(w,2),nn.Conv2d(w,4,1))
    def forward(self,X,mask,B):
        # X [day,24,17,13,4] normalized; B normalized fine base.
        d=X.shape[0];m=mask[:,:,None,None,None].expand(-1,-1,17,13,1).to(X.dtype)
        f=self.enc(torch.cat([X*m,m],-1).reshape(d*24,17,13,5).permute(0,3,1,2))
        q=f.reshape(d,24,self.w,221).permute(0,3,1,2).reshape(d*221,24,self.w)+self.time[None]
        if self.kind=='gru':z=self.temporal(q)[0]
        else:z=self.temporal(q.transpose(1,2)).transpose(1,2)
        f=f+z.reshape(d,221,24,self.w).permute(0,2,3,1).reshape(d*24,self.w,17,13)
        fine=F.grid_sample(f,self.G.expand(d*24,-1,-1,-1).to(f.dtype),align_corners=True)
        inp=torch.cat([fine,B.reshape(d*24,70,35,4).permute(0,3,1,2).to(f.dtype),self.S.expand(d*24,-1,-1,-1).to(f.dtype)],1)
        return self.decoder(inp).permute(0,2,3,1).reshape(d,24,70,35,4)


def prepare(X,t,st,s):
    x,m,di,h=pack((X-s['mu_x'])/s['sd_x'],t);base=interp(X,grid(st))+s['bias'][hour(t)]
    b,_,_,_=pack((base-s['mu_y'])/s['sd_y'],t); return x,m,b,base,di,h


def infer(net,X,t,st,s,dev,bs=1):
    x,m,b,base,di,h=prepare(X,t,st,s);out=[];net.eval()
    with torch.no_grad():
        for i in range(0,len(x),bs):out.append(net(torch.from_numpy(x[i:i+bs]).to(dev),torch.from_numpy(m[i:i+bs]).to(dev),torch.from_numpy(b[i:i+bs]).to(dev)).float().cpu().numpy())
    P=base+np.concatenate(out)[di,h]*s['scale'];P[...,0]=P[...,0].clip(0,100);return P.astype(np.float32)

class CorridaDaily14:
    def __init__(self,folder,st=None,dev=None):
        from pathlib import Path
        import json
        p=Path(folder);self.cfg=json.loads((p/'args.json').read_text());self.s=dict(np.load(p/'stats.npz'));self.st=st if st is not None else dict(np.load(Path(__file__).resolve().parent/'data/static.npz'));self.dev=dev or ('cuda' if torch.cuda.is_available() else 'cpu');self.net=Daily14(self.st,self.s['static'],self.cfg['width'],self.cfg['kind']).to(self.dev);self.net.load_state_dict(torch.load(p/'model.pt',map_location=self.dev,weights_only=True))
    def predecir(self,X,t):return infer(self.net,X,np.asarray(t).astype(str),self.st,self.s,self.dev)
