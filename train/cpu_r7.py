import argparse,json,sys,time
from pathlib import Path
import numpy as np,torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cpu_noche import masks,score
from modelo_r7_cpu import fit,predict
import joblib

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--fold',type=int,default=0);p.add_argument('--full',action='store_true');p.add_argument('--threads',type=int,default=8);p.add_argument('--kind',choices=['pls','trees','rff','hist'],required=True);p.add_argument('--context',choices=['local','day'],default='local');p.add_argument('--components',type=int,default=48);p.add_argument('--bandwidth',type=float,default=2.);p.add_argument('--alpha',type=float,default=.3);p.add_argument('--phase',type=float,default=.5);p.add_argument('--strength',type=float,default=1.);p.add_argument('--neighbors',type=int,default=40);p.add_argument('--bias_days',type=int,default=14);p.add_argument('--whiten',action='store_true');p.add_argument('--rank',type=int,default=48);p.add_argument('--trees',type=int,default=300);p.add_argument('--leaf',type=int,default=8);p.add_argument('--rff',type=int,default=768);a=p.parse_args(); cfg=vars(a);torch.set_num_threads(min(a.threads,8)); start=time.time()
    out=ROOT/'train/runs'/a.name;out.mkdir(parents=True,exist_ok=True);(out/'DONE').unlink(missing_ok=True)
    tr=np.load(ROOT/'data/train.npz');st=dict(np.load(ROOT/'data/static.npz'));X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str); m,v,_,_=masks(t,a.fold,a.full)
    with threadpool_limits(limits=a.threads):
        s=fit(X,Y,t,st,m,cfg);joblib.dump(s,out/'eof_state.joblib',compress=3)
        if a.full:
            te=np.load(ROOT/'data/test.npz');P=predict(te['X'],te['times'].astype(str),st,s,cfg);np.save(out/'test_pred.npy',P);row={}
        else:
            # Match context behavior in training: predict on whole GFS train sequence, then select val.
            P=predict(X,t,st,s,cfg)[v];np.save(out/'val_pred.npy',P);np.save(out/'val_times.npy',t[v]);row=score(P,Y[v],t[v]);print(row,flush=True)
    (out/'args.json').write_text(json.dumps(cfg,indent=2));(out/'result.json').write_text(json.dumps(dict(name=a.name,protocol='forward',minutes=(time.time()-start)/60,**row),indent=2));(out/'DONE').write_text('ok')
if __name__=='__main__':main()
