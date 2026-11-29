"""Mezcla fija, explícita, del ensamble de 18 miembros y uno nuevo. No ajusta pesos en fold 0."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from cpu_noche import masks,score
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'train/runs'
def read(p): return {k:np.array(v,np.float32) for k,v in json.loads(p.read_text()).items()}
def normal(w):
    s=sum(w.values()); assert np.all(s>0); return {k:v/s for k,v in w.items()}
def pred(w,fold):
    out=None
    for n,v in w.items():
        folder=n if fold is None else n.removeprefix('full_')+f'_f{fold}'
        p=RUNS/folder/('test_pred.npy' if fold is None else 'val_pred.npy'); x=np.load(p,mmap_mode='r')
        if out is None:out=np.zeros_like(x)
        assert x.shape==out.shape; out+=x*v
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--alpha',type=float,nargs='+',default=[.2]);p.add_argument('--old',type=Path,default=ROOT/'models/ensamble.json');p.add_argument('--new',type=Path,default=RUNS/'noche_weights.json'); p.add_argument('--submission',action='store_true'); a=p.parse_args(); alpha=np.array(a.alpha,np.float32); assert len(alpha) in [1,4] and np.all((alpha>=0)&(alpha<=1))
    old,new=normal(read(a.old)),normal(read(a.new)); mix={}
    for n,w in old.items():mix[n]=w*(1-alpha)
    for n,w in new.items():mix[n]=mix.get(n,0)+w*alpha
    if not a.submission:
        tr=np.load(ROOT/'data/train.npz'); t=tr['times'].astype(str); Y=tr['Y']; _,v,_,_=masks(t,0); yo=Y[v]; tt=t[v]; print('Actual:',score(pred(old,0),yo,tt)); print('Nuevo:',score(pred(new,0),yo,tt)); print('Mezcla fija:',score(pred(mix,0),yo,tt)); print('Fold 0 exploratorio: no optimizar alpha mirando repetidamente este fold.');return
    P=pred(mix,None); assert np.isfinite(P).all(); P[...,0]=P[...,0].clip(0,100); t=np.load(ROOT/'data/test.npz')['times'].astype(str); s=pd.read_csv(ROOT/'data/sample_submission.csv'); parts=s.id.str.split('_',expand=True); ti=parts[0].map({k:i for i,k in enumerate(t)}); assert ti.notna().all(); s[['RH','T','U','V']]=P[ti.to_numpy(),parts[1].astype(int).to_numpy(),parts[2].astype(int).to_numpy()]; s.to_csv(RUNS/'submission_hibrida.csv',index=False,float_format='%.5f'); (RUNS/'hibrido_weights.json').write_text(json.dumps({k:v.tolist() for k,v in mix.items()},indent=2)); print('Guardado submission_hibrida.csv y hibrido_weights.json')
if __name__=='__main__': main()
