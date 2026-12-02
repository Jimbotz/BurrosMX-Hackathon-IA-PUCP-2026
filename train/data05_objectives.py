"""Two-task symmetric PCGrad, using the same scalar objective as its control."""
import torch
from torch.nn import functional as F

def task_losses(pred,y,weight,scale,ref,ms):
    def per(p,t):
        return (((p-t)*scale).square().mul(weight).mean((0,1,2)).add(1e-8).sqrt()/ref)
    v=per(pred,y)
    if ms:
        for k in (3,9):
            pool=lambda z:F.avg_pool2d(z.permute(0,3,1,2),k,ceil_mode=True).permute(0,2,3,1)
            v=v+ms/2*per(pool(pred),pool(y))
    return v[:2].mean(),v[2:].mean()

def pcgrad(losses,params):
    """Project each conflicting gradient against the other ORIGINAL gradient.
    For two equally weighted tasks, no conflict gives grad(mean(losses)).
    None grads are treated as zeros for projection; unused in both stay None.
    No AMP for this branch; matched no-AMP control is required.
    """
    params=tuple(p for p in params if p.requires_grad)
    ga=torch.autograd.grad(losses[0],params,retain_graph=True,allow_unused=True)
    gb=torch.autograd.grad(losses[1],params,allow_unused=True)
    with torch.no_grad():
        active=[(p,a,b) for p,a,b in zip(params,ga,gb) if a is not None or b is not None]
        va=torch.cat([(a if a is not None else torch.zeros_like(p)).reshape(-1) for p,a,b in active]);vb=torch.cat([(b if b is not None else torch.zeros_like(p)).reshape(-1) for p,a,b in active])
        dot=torch.dot(va,vb);na=torch.dot(va,va);nb=torch.dot(vb,vb)
        if not torch.isfinite(torch.stack((dot,na,nb))).all():raise FloatingPointError('PCGrad nonfinite gradient')
        neg=dot.clamp_max(0);ca=neg/nb.clamp_min(1e-12);cb=neg/na.clamp_min(1e-12)
        g=.5*((1-cb)*va+(1-ca)*vb);offset=0
        for p,a,b in active:
            p.grad=g[offset:offset+p.numel()].reshape_as(p).clone();offset+=p.numel()
        return torch.stack((dot/(na*nb).clamp_min(1e-24).sqrt(),(dot<0).float()))
