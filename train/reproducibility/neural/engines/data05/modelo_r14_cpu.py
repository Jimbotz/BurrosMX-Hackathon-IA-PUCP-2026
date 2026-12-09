"""CPU: regularización de divergencia 2D de flujo integrado y regresión local.
No es WindNinja ni conservación de masa atmosférica 3D. D es un espesor hipotético.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.ndimage import gaussian_filter
from modelo import interp,grid,hour,windows

def divergence(dem,depth):
    H,W=dem.shape; K=H*W
    # Interior central differences, open boundaries (no imposed zero normal flux).
    d=np.clip((depth+gaussian_filter(dem,3)-dem)/depth,.3,3).ravel() if depth else np.ones(K)
    rr=[];cc=[];vv=[]
    for i in range(1,H-1):
        for j in range(1,W-1):
            k=i*W+j; r=len(rr)//4
            for c,v in [(k+1,d[k+1]/2),(k-1,-d[k-1]/2),(K+k+W,d[k+W]/2),(K+k-W,-d[k-W]/2)]:rr.append(r);cc.append(c);vv.append(v)
    return sparse.csr_matrix((vv,(rr,cc)),shape=((H-2)*(W-2),2*K))

def project(UV,dem,depth,lam):
    if lam==0:return UV.copy()
    D=divergence(dem,depth); A=sparse.eye(D.shape[0],format='csc')+lam*(D@D.T).tocsc(); solve=splu(A)
    k=dem.size; out=np.empty_like(UV)
    for i in range(0,len(UV),64):
        a=UV[i:i+64].reshape(-1,k,2).transpose(2,1,0).reshape(2*k,-1).astype(np.float64)
        b=a-lam*(D.T@solve.solve(D@a)); out[i:i+64]=b.reshape(2,k,-1).transpose(2,1,0).reshape(-1,*dem.shape,2)
    return out

def fields(X,t,st,depth,lam):
    I=interp(X,grid(st)); P=I.copy(); P[...,2:]=project(I[...,2:],st['dem'],depth,lam)
    return I,P

def features(I,P,t,kind):
    # Physical units with fixed scaling, no fit from validation/test.
    x=I.copy();x[...,0]=(x[...,0]-50)/25;x[...,1]=(x[...,1]-280)/8;x[...,2:]/=5
    u,v=x[...,2],x[...,3]; sp=np.hypot(u,v)
    wind=[u,v,sp,u*sp,v*sp,(P[...,2]-I[...,2])/5,(P[...,3]-I[...,3])/5]
    if kind=='local':
        w=windows(x,t,[-3,3],True); wind += [w[:,1,...,2]-w[:,0,...,2],w[:,1,...,3]-w[:,0,...,3],x[...,2]-w[:,2,...,2],x[...,3]-w[:,2,...,3]]
    return np.stack([np.ones_like(u),x[...,0],x[...,1],*wind],-1).astype(np.float32)

def fit(X,Y,t,st,trn,depth,lam,kind,reg):
    I,P=fields(X,t,st,depth,lam); h=hour(t); D=Y-P; ts=pd.to_datetime(t,format='%Y%m%d%H'); recent=trn & (ts>=ts[trn].max()-pd.Timedelta(days=14))
    bias=np.stack([D[recent&(h==k)].mean(0) if (recent&(h==k)).sum()>=4 else D[trn&(h==k)].mean(0) for k in range(24)]).astype(np.float32)
    if kind=='projection':return {'bias':bias}
    F=features(I,P,t,kind); H,W=st['dem'].shape; q=F.shape[-1]; coeff=np.empty((24,H,W,q,4),np.float32)
    # Learn local per-cell corrections; share observations across adjacent UTC hours.
    for k in range(24):
        m=trn & (np.minimum((h-k)%24,(k-h)%24)<=2); A=F[m].reshape(-1,H*W,q); R=(D[m]-bias[h[m]]).reshape(-1,H*W,4)
        G=np.einsum('tpi,tpj->pij',A,A,optimize=True,dtype=np.float64)/len(A); C=np.einsum('tpi,tpj->pij',A,R,optimize=True,dtype=np.float64)/len(A)
        coeff[k]=np.linalg.solve(G+reg*np.eye(q),C).reshape(H,W,q,4).astype(np.float32)
    return {'bias':bias,'coef':coeff}

def predict(X,t,st,cfg,stats):
    I,P=fields(X,t,st,cfg['depth'],cfg['lam']); h=hour(t); Q=P.copy(); P+=stats['bias'][h]
    if cfg['kind']!='projection':
        # features must use un-biased projected field
        F=features(I,Q,t,cfg['kind'])
        for i in range(0,len(t),24):
            ix=slice(i,i+24);P[ix]+=np.einsum('thwi,thwij->thwj',F[ix],stats['coef'][h[ix]],optimize=True)
    P[...,0]=P[...,0].clip(0,100);return P.astype(np.float32)

class CorridaCPU14:
    def __init__(self,carpeta,st=None):
        from pathlib import Path
        import json
        p=Path(carpeta);self.cfg=json.loads((p/'args.json').read_text());self.stats=dict(np.load(p/'stats.npz'));self.st=st if st is not None else dict(np.load(Path(__file__).resolve().parent/'data/static.npz'))
    def predecir(self,X,t):return predict(X,np.asarray(t).astype(str),self.st,self.cfg,self.stats)
