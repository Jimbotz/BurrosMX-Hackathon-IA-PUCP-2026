"""R7: research architectures. Same physical inference interface as R6."""
import torch
from torch import nn
import torch.nn.functional as F
from modelo_r6 import ResearchNet, Block, normalized_context

class Axial(nn.Module):
    def __init__(self,w):
        super().__init__(); self.row=nn.MultiheadAttention(w,4,batch_first=True); self.col=nn.MultiheadAttention(w,4,batch_first=True); self.n1=nn.LayerNorm(w); self.n2=nn.LayerNorm(w)
    def forward(self,x):
        b,c,h,w=x.shape; y=x.permute(0,2,3,1).reshape(b*h,w,c); q=self.n1(y); y=y+self.row(q,q,q,need_weights=False)[0]; y=y.reshape(b,h,w,c).transpose(1,2).reshape(b*w,h,c); q=self.n2(y); y=y+self.col(q,q,q,need_weights=False)[0]; return y.reshape(b,w,h,c).permute(0,3,2,1).contiguous()

class Research7(ResearchNet):
    def __init__(self,cfg,st,S):
        kind=cfg['arch_r6']; base=dict(cfg,arch_r6={'axial':'dilated','filter':'moe','state':'dilated','haar':'pyramid','varmoe':'moe','opmoe':'operator'}.get(kind,kind)); super().__init__(base,st,S); self.kind7=kind; w=self.w
        if kind=='axial': self.axial=nn.Sequential(Axial(w),Axial(w)); self.ax_out=nn.Conv2d(w,4,1)
        if kind=='filter':
            self.filter_gate=nn.Conv2d(w,9,1); self.filter_in=nn.Conv2d(w,w,1); self.filter_out=nn.Conv2d(w,4,1)
        if kind=='state':
            self.state_in=nn.Conv2d(self.C,w,1); self.state_gate=nn.Conv2d(self.C,w,1); self.decay=nn.Parameter(torch.zeros(w)); self.state_out=nn.Conv2d(w,w,3,padding=1)
        if kind=='haar': self.haar=nn.Sequential(nn.Conv2d(4*w,w,1),Block(w),nn.Conv2d(w,4,1))
        if kind in ('varmoe','opmoe'):
            self.experts7=nn.ModuleList([nn.Sequential(Block(w,d),nn.Conv2d(w,4,1)) for d in (1,2,4,8)]); self.gate7=nn.Conv2d(w,16,1)
    def forward(self,lo,hh,hi):
        kind=self.kind7
        if kind not in ('axial','filter','state','haar','varmoe','opmoe'):return super().forward(lo,hh,hi)
        b=lo.shape[0]; fc=self.enc(lo)+self.cond(hh)[:,:,None,None]
        if kind=='state':
            # State-space-inspired gated diagonal recurrence; not Mamba.
            seq=lo.reshape(b,self.L,self.C,17,13); state=torch.zeros_like(fc)
            for i in range(self.L):
                u=seq[:,i]; v=self.state_in(u); a=torch.sigmoid(self.state_gate(u)+self.decay[None,:,None,None]); state=a*state+(1-a)*v
            fc=fc+self.state_out(state)
        f=F.grid_sample(fc,self.G.expand(b,-1,-1,-1).to(fc.dtype),align_corners=True); S=self.S.expand(b,-1,-1,-1).to(f.dtype); h=hh[:,:,None,None].expand(-1,-1,70,35).to(f.dtype)
        z=self.blocks(self.stem(torch.cat([f,hi.to(f.dtype),S,h],1))); pred=self.out(z)
        if kind=='axial':
            low=F.avg_pool2d(z,2,ceil_mode=True); pred=pred+F.interpolate(self.ax_out(self.axial(low)),size=z.shape[-2:],mode='bilinear',align_corners=False)
        if kind=='filter':
            # Spatially varying normalized 3x3 filter, shared across latent channels.
            p=F.pad(self.filter_in(z),(1,1,1,1),mode='replicate'); a=self.filter_gate(z).softmax(1); q=sum(p[:,:,i:i+70,j:j+35]*a[:,i*3+j:i*3+j+1] for i in range(3) for j in range(3)); pred=pred+self.filter_out(q)
        if kind=='haar':
            p=F.pad(z,(0,1,0,0),mode='replicate'); a,b1,c,d=p[:,:,::2,::2],p[:,:,::2,1::2],p[:,:,1::2,::2],p[:,:,1::2,1::2]; bands=torch.cat([(a+b1+c+d)/2,(a-b1+c-d)/2,(a+b1-c-d)/2,(a-b1-c+d)/2],1); pred=pred+F.interpolate(self.haar(bands),size=(70,35),mode='bilinear',align_corners=False)
        if kind in ('varmoe','opmoe'):
            g=self.gate7(z).reshape(b,4,4,70,35).softmax(1); pred=pred+sum(ex(z)*g[:,i] for i,ex in enumerate(self.experts7))
        if kind=='opmoe':
            a=self.branch(F.adaptive_avg_pool2d(fc,(4,3))).reshape(b,4,self.rank); t=self.trunk(S).reshape(b,4,self.rank,70,35); pred=pred+torch.einsum('bvr,bvrhw->bvhw',a,t)/self.rank**.5
        return pred.permute(0,2,3,1)

def build(cfg,st,S):return Research7(cfg,st,S)
