"""Final trained stages. Requires genuine FUSION41 inference; no archived predictions in live mode."""
from pathlib import Path
import json
import numpy as np
import cross78 as cross
import split81 as split
from correctores.init53_inference import Corrector
HERE=Path(__file__).resolve().parent

def fusion41(hybrid32,oro0,oro1,flat0,flat1,local):
    # Same operation ordering as export_fusion41_experimental.py.
    b=np.asarray(hybrid32,dtype=np.float64); arrays=[np.asarray(x) for x in (oro0,oro1,flat0,flat1,local)]
    if b.ndim!=4 or b.shape[1:]!=(70,35,4) or not all(x.shape==b.shape and np.isfinite(x).all() for x in arrays) or not np.isfinite(b).all():raise ValueError('Invalid or misaligned members')
    oro=(arrays[0]+arrays[1])/2;flat=(arrays[2]+arrays[3])/2
    q=b.copy();q[...,2]=b[...,2]+.10*(oro[...,2]-b[...,2])+.05*(arrays[4][...,2]-b[...,2]);q[...,3]=b[...,3]+.05*(flat[...,3]-b[...,3]);return q

class FinalModel:
    def __init__(self,folder=HERE):
        self.folder=Path(folder);self.init=Corrector(self.folder/'correctores','init53')
        m=json.loads((self.folder/'split81_export_manifest.json').read_text())
        unpack=lambda d:{int(h):(np.asarray(sd),np.asarray(w)) for h,(sd,w) in d.items()}
        self.linear=unpack(m['linear_fit']);self.spectral=unpack(m['models']['split81_tu']['fit'])
    def apply(self,X,t,tt,base,version='split81_tu'):
        X=np.asarray(X);t=np.asarray(t).astype(str);tt=np.asarray(tt).astype(str);base=np.asarray(base,dtype=float)
        if not len(tt) or not np.all(t[1:]>t[:-1]) or not np.all(tt[1:]>tt[:-1]):raise ValueError('Invalid chronology')
        ix=np.searchsorted(t,tt)
        if np.any(ix>=len(t)) or not np.array_equal(t[ix],tt):raise ValueError('Missing requested timestamps')
        p=self.init.apply(X[ix],tt,base)
        if version=='init53':return p
        if version not in ('split81_t','split81_tu'):raise ValueError('Unknown version')
        x,_,ok=cross.features(X,t,self.init.s,tt)
        q=split.predict(p,x,tt,ok,self.linear,.25)
        q[...,1]=split.predict(p,split.extra(x,'spectral'),tt,ok,self.spectral,.25)[...,1]
        if version=='split81_tu':q[...,2]=split.predict(p,x,tt,ok,self.linear,.5)[...,2]
        return q
