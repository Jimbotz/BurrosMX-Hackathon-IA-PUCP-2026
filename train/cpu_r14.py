import argparse,json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cpu_noche import masks,score
from modelo_r14_cpu import fit,predict

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--fold',type=int,default=0);p.add_argument('--full',action='store_true');p.add_argument('--threads',type=int,default=9);p.add_argument('--depth',type=float,default=1200);p.add_argument('--lam',type=float,default=1);p.add_argument('--reg',type=float,default=.5);p.add_argument('--kind',choices=['projection','local','linear'],default='projection');a=p.parse_args();c=vars(a)
    with threadpool_limits(limits=a.threads):
        import torch;torch.set_num_threads(a.threads)
        tr=np.load(ROOT/'data/train.npz');X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str);st=dict(np.load(ROOT/'data/static.npz'));m,v,_,_=masks(t,a.fold,a.full)
        out=ROOT/'train/runs'/a.name;out.mkdir(parents=True,exist_ok=True)
        stats=fit(X,Y,t,st,m,a.depth,a.lam,a.kind,a.reg);np.savez(out/'stats.npz',**stats);(out/'args.json').write_text(json.dumps(c,indent=2));r={'name':a.name,'args':c,'protocol':'forward'}
        if a.full:
            te=np.load(ROOT/'data/test.npz');P=predict(te['X'],te['times'].astype(str),st,c,stats);assert np.isfinite(P).all();np.save(out/'test_pred.npy',P)
        else:
            P=predict(X,t,st,c,stats)[v];assert np.isfinite(P).all();np.save(out/'val_pred.npy',P);np.save(out/'val_times.npy',t[v]);r.update(score(P,Y[v],t[v]))
        (out/'result.json').write_text(json.dumps(r,indent=2));(out/'DONE').write_text('ok');print(r,flush=True)
if __name__=='__main__':main()
