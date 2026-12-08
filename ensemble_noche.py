"""Adaptador del producto para ensambles mixtos, carga cada miembro secuencialmente."""
import json
from pathlib import Path
import numpy as np
from modelo_noche import Corrida
from train.cpu_noche import predict_saved

def predecir_ensamble(X,t,st,pesos,raiz,device=None,bs=8,threads=4):
    weights=json.loads(Path(pesos).read_text()) if isinstance(pesos,(str,Path)) else pesos
    w={k:np.asarray(v,np.float32) for k,v in weights.items()}; total=sum(w.values()); assert np.all(total>0)
    P=np.zeros((len(t),70,35,4),np.float32)
    for n,v in w.items():
        if not np.any(v):continue
        folder=Path(raiz)/n; cfg=json.loads((folder/'args.json').read_text())
        if cfg.get('kind') in ['ridge','boost']: pred=predict_saved(folder,X,t,st,threads)
        else:
            net=Corrida(folder,st=st,dev=device); pred=net.predecir(X,t,bs=bs); del net
        P+=pred*(v/total)
    P[...,0]=P[...,0].clip(0,100); return P
