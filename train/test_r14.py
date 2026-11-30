"""Synthetic smoke tests; no official train or test data needed."""
import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from modelo import grid,interp,static_feats
from modelo_r14 import build,wind_extra
from modelo_r14_daily import Daily14
from modelo_r14_cpu import project,divergence
from adaptativo_r14 import fit,metrics,combine

def main():
    torch.set_num_threads(2);rng=np.random.default_rng(12);rr,cc=np.mgrid[:70,:35]
    st=dict(gfs_lats=np.linspace(-7.25,-11.25,17),gfs_lons=np.linspace(-79,-76,13),wrf_lats=np.linspace(-10.26,-8.4,70),wrf_lons=np.linspace(-78.03,-77.1,35),dem=(1500+rr*22+300*np.sin(cc/5)+200*np.sin(rr/8)).astype('f'))
    S=static_feats(st['dem'],True);X=rng.normal(size=(2,17,13,4)).astype('f')+np.array([50,280,-2,1],np.float32)
    cfg=dict(feats=['vap','daily','wind'],lags=[-3,-2,-1,0,1,2,3],init=True,hour_onehot=True,width=8,rank_r6=8)
    for kind in ['moe','warp','operator','dilated','pyramid','axial','haar','state','varmoe']:
        for mode in ['none','matrix','rotation'] if kind in ('moe','warp','operator') else ['none']:
            c=dict(cfg,arch_r6=kind,wind_r14=mode);m=build(c,st,S);hi=torch.randn(2,4,70,35)
            if mode!='none':hi=torch.cat([hi,torch.from_numpy(wind_extra(X,st,np.ones(4))).permute(0,3,1,2)],1)
            y=m(torch.randn(2,m.L*m.C,17,13),torch.randn(2,26),hi);assert y.shape==(2,70,35,4) and torch.isfinite(y).all();y.square().mean().backward()
    m=build(dict(cfg,arch_r6='moe',day_r6=True,film_r14=True),st,S);a=torch.randn(2,m.L,m.C,17,13);a[:,:,-1]=1;y=m(a.flatten(1,2),torch.randn(2,26),torch.randn(2,4,70,35));y.mean().backward()
    for k in ['gru','conv']:
        m=Daily14(st,S,8,k);y=m(torch.randn(1,24,17,13,4),torch.ones(1,24,dtype=torch.bool),torch.randn(1,24,70,35,4));assert y.shape==(1,24,70,35,4);y.square().mean().backward()
    u=interp(X,grid(st))[...,2:];D=divergence(st['dem'],1200);q=project(u,st['dem'],1200,1);flat=lambda a:a.reshape(len(a),2450,2).transpose(2,1,0).reshape(4900,-1);assert np.linalg.norm(D@flat(q))<=np.linalg.norm(D@flat(u))+1e-6
    K=3;T=16;z=np.digitize(st['dem'],[1000,3000]);tt=np.array([d+f'{h:02}' for d in ['20240516','20240517'] for h in range(0,24,3)]);reg=np.tile([0,1,2,3],4);Y=np.broadcast_to(np.array([50,280,0,0],np.float32),(T,70,35,4)).copy();P=[Y+rng.normal(size=Y.shape).astype('f') for _ in range(K)];G=np.zeros((4,8,3,4,K,K));M=np.zeros((4,8,3,4,K));N=np.zeros((4,8,3),int)
    for i in range(T):
        for j in range(3):
            a=np.stack([(p[i][z==j]-Y[i][z==j]) for p in P]);h=int(tt[i][-2:])//3;g=reg[i];N[g,h,j]+=sum((z==j).ravel())
            for v in range(4):G[g,h,j,v]+=a[:,:,v]@a[:,:,v].T;M[g,h,j,v]+=a[:,:,v].sum(1)
    for mode in ['equal','variable','hour_height','regime']:
        w,b=fit((G,M,N),list(range(K)),mode,np.ones(K)/K);s,rm=metrics((G,M,N),list(range(K)),w,b);y=combine(P,tt,reg,z,w,b);assert np.allclose(w.sum(-1),1) and np.allclose(rm,np.sqrt(np.mean((Y-y)**2,axis=(0,1,2),dtype=np.float64)),atol=1e-4)
    print('R14 OK: arquitecturas, gradientes, proyección y métricas de ensamble.')
if __name__=='__main__':main()
