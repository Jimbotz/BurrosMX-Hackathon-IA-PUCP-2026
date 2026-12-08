"""Inferencia reproducible de candidatos R3 para el producto, sin train.npz."""
import json
from pathlib import Path
import numpy as np
from modelo import hour
from modelo_noche import Corrida
from modelo_r3 import DewCorrida
from modelo_r4 import Corrida as R4Corrida
from modelo_r5 import Corrida as R5Corrida
from train.cpu_noche import predict_saved
from train.cpu_r3_physics import predict_saved as predict_physics

def predecir(X,t,st,plan,raiz,candidate='adaptive',device=None,bs=8,threads=4):
    plan=json.loads(Path(plan).read_text()) if isinstance(plan,(str,Path)) else plan
    c=plan['candidates'][candidate];w=np.asarray(c['weights'],np.float32);b=np.asarray(c['bias'],np.float32);t=np.asarray(t).astype(str);z=np.digitize(st['dem'],plan['elevation_edges']);h=hour(t)//3
    assert np.allclose(w.sum(-1),1) and np.all(w>=0)
    # Sequential model loading; weights and offsets depend only on time and terrain.
    P=b[h[:,None,None],z[None,:,:]].copy()
    for i,n in enumerate(c['names']):
        folder=Path(raiz)/n; cfg=json.loads((folder/'args.json').read_text());
        if cfg.get('physics'): pred=predict_physics(folder,X,t,st,threads)
        elif cfg.get('kind'): pred=predict_saved(folder,X,t,st,threads)
        else:
            net=(R5Corrida if 'focus_r5' in cfg else R4Corrida if cfg.get('arch_r4') else DewCorrida if cfg.get('dewpoint') else Corrida)(folder,st=st,dev=device);pred=net.predecir(X,t,bs=bs);del net
        for start in range(0,len(t),12):
            ix=slice(start,min(start+12,len(t))); P[ix]+=pred[ix]*w[h[ix,None,None],z[None,:,:],:,i]
        del pred
    P[...,0]=P[...,0].clip(0,100); assert np.isfinite(P).all(); return P
