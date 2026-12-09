"""Provisional FUSION05 candidates based on fixed DATA07 OOF recipes; never submits."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np,pandas as pd
from runner import sha,valid
HERE=Path(__file__).resolve().parent
BASE_SHA='430a471af7526c6fa61227ae60d983ad76fc298bf80d5d8bed89ba8fd074968b'

def export(root):
 root=Path(root);runs=root/'train/runs';tasks=json.loads((HERE/'plan.json').read_text())['local'][:6]
 if not all((runs/t['name']/'DONE').is_file() for t in tasks):return False
 for t in tasks:valid(runs/t['name'],t,root)
 base=runs/'submission_burrosmx_fusion04b.csv'
 if not base.exists():raise FileNotFoundError(base)
 assert sha(base)==BASE_SHA,'FUSION04B hash mismatch'
 sample=pd.read_csv(root/'data/sample_submission.csv',dtype={'id':str});b=pd.read_csv(base,dtype={'id':str});V=['RH','T','U','V'];assert list(b.columns)==['id']+V and sample.id.equals(b.id) and len(b)==646800 and b.id.is_unique
 with np.load(root/'data/test.npz') as d:t=d['times'].astype(str)
 ids=b.id.str.split('_',expand=True);ti=ids[0].map({x:i for i,x in enumerate(t)}).to_numpy();assert np.isfinite(ti).all();ti=ti.astype(int);r=ids[1].astype(int).to_numpy();c=ids[2].astype(int).to_numpy();assert (r>=0).all() and (r<70).all() and (c>=0).all() and (c<35).all()
 baseval=b[V].to_numpy(dtype=np.float64);assert np.isfinite(baseval).all();pred=baseval.copy()
 for variant,j in [('thermo',0),('temp',1),('ssl16',3)]:
  pp=[np.load(runs/x['name']/'test_pred.npy',mmap_mode='r')[ti,r,c,j].astype(np.float64) for x in tasks if x['variant']==variant];assert len(pp)==2;pred[:,j]=sum(pp)/2
 for label,w in [('a',[.1,.2,0,.2]),('b',[.2,.3,0,.3])]:
  a=np.array(w);x=(1-a)*baseval+a*pred;x[:,0]=np.clip(x[:,0],0,100);assert np.isfinite(x).all();out=runs/f'submission_burrosmx_fusion05{label}_provisional.csv';tmp=out.with_suffix('.tmp');frame=pd.DataFrame(x,columns=V);frame.insert(0,'id',b.id);frame.to_csv(tmp,index=False,float_format='%.8f');os.replace(tmp,out);print('FUSION05 PROVISIONAL',out,sha(out),flush=True)
 return True
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();assert export(a.root),'Six FULL candidates not ready'
