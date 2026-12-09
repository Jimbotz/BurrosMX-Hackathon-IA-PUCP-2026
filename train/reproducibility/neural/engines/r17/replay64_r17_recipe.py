"""Audit the fixed historical R17 blend from archived predictions. No training, no AWS, no weight fitting."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

HASH = {
    'test.npz':'97894492e5caae72e45b09f0d4d8bd87e03c12e5029f33d276b353870aa5c0bd',
    'static.npz':'0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165',
    'sample_submission.csv':'507d20c815b09f253b43696dc611312355672f1552d2b313e940b32f7f0ca6a7',
    'r17_meta_plan.json':'4955036c8fb6486953c67443262262f121e4f1facc040a5fbd65fa121082676d',
    'submission_r17_meta_plan_selected.csv':'f348cb08438b9f0ece0966454473c6d53ff70713b087975f525ce979ba187fcd',
}
VARS=['RH','T','U','V']

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def verify(p):
    require(p.is_file(),'missing '+str(p))
    require(sha(p)==HASH[p.name],'hash mismatch '+str(p))
    return p

def hour(ts): return np.array([int(k[-2:]) for k in ts])

def regimes(X,q):
    u=X[:,6:11,4:9,2:4].mean((1,2))
    return (2*(np.linalg.norm(u,axis=1)>q)+(u[:,0]<0)).astype(int)

def combine(P,ts,reg,z,w,b):
    # Same accumulation order and FP32 operations as train/adaptativo_r14.py.
    out=np.empty((len(ts),70,35,4),np.float32); hh=hour(ts)//3
    for k in range(0,len(ts),8):
        ix=np.arange(k,min(k+8,len(ts))); tmp=np.empty((len(ix),2450,4),np.float32)
        for j in range(3):
            pix=np.flatnonzero(z.ravel()==j);tmp[:,pix,:]=b[reg[ix],hh[ix],j,None,:]
            for i,p in enumerate(P):tmp[:,pix,:]+=p[ix].reshape(len(ix),2450,4)[:,pix,:]*w[reg[ix],hh[ix],j,:,i][:,None,:].astype(np.float32)
        out[ix]=tmp.reshape(-1,70,35,4)
    require(np.isfinite(out).all(),'nonfinite blend');out[...,0]=out[...,0].clip(0,100);return out

class Selected:
    def __init__(self,arr,indices): self.arr=arr; self.indices=np.asarray(indices)
    def __getitem__(self,ix): return self.arr[self.indices[ix]]

def audit(a):
    root=a.ml.resolve();data=root/'data';runs=root/'train/runs';out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    for n in ['test.npz','static.npz','sample_submission.csv']:verify(data/n)
    plan=json.loads(verify(a.plan).read_text(encoding='utf-8-sig'));m=plan['candidates']['selected'];names=m['members'];w=np.array(m['weights'],float);b=np.array(m['bias'],float)
    require(len(names)==135 and len(set(names))==135 and w.shape==(4,8,3,4,135) and b.shape==(4,8,3,4),'plan shape');require(np.isfinite(w).all() and np.isfinite(b).all() and (w>=0).all() and np.allclose(w.sum(-1),1),'invalid plan')
    sample=pd.read_csv(data/'sample_submission.csv',dtype={'id':str},usecols=['id']);ref=pd.read_csv(verify(runs/'submission_r17_meta_plan_selected.csv'),dtype={'id':str})
    require(len(sample)==646800 and sample.id.is_unique and list(ref)==['id']+VARS and ref.id.equals(sample.id),'reference IDs')
    require(np.isfinite(ref[VARS].to_numpy()).all(),'nonfinite reference')
    te=np.load(data/'test.npz',allow_pickle=False);t=te['times'].astype(str);X=te['X'];z=np.digitize(np.load(data/'static.npz',allow_pickle=False)['dem'],[1000,3000]);parts=sample.id.str.split('_',expand=True);rr=parts[1].astype(int).to_numpy();cc=parts[2].astype(int).to_numpy();ev=np.unique(parts[0]);ix=pd.Index(t).get_indexer(ev);ti=pd.Index(ev).get_indexer(parts[0]);require(len(t)==792 and len(ev)==264 and X.shape==(792,17,13,4) and np.all(ix>=0) and np.all(hour(ev)%3==0) and ((rr>=0)&(rr<70)&(cc>=0)&(cc<35)).all(),'test alignment')
    P=[];rows=[];errors=[]
    for n in names:
        d=runs/('full_'+n.removeprefix('full_'))
        try:
            require((d/'DONE').is_file(),'missing DONE');c=json.loads((d/'args.json').read_text(encoding='utf-8-sig'));require(c.get('full') is True,'not FULL')
            p=np.load(d/'test_pred.npy',mmap_mode='r',allow_pickle=False);require(p.shape==(len(t),70,35,4) and p.dtype==np.float32,'bad shape/dtype')
            alignment='ORIGINAL_TEST_ORDER_ASSUMED'
            if (d/'test_times.npy').is_file():
                require(np.array_equal(np.load(d/'test_times.npy',allow_pickle=False).astype(str),t),'time mismatch');alignment='EXPLICIT_TIMES_VERIFIED'
            require(np.isfinite(p[ix]).all(),'nonfinite prediction')
            P.append(Selected(p,ix));rows.append({'name':n,'path':str(d),'prediction_sha256':sha(d/'test_pred.npy'),'status':'ARCHIVED_PREDICTION_VERIFIED','time_alignment':alignment})
        except Exception as e:errors.append({'name':n,'path':str(d),'error':str(e)})
        if (len(rows)+len(errors))%15==0:print('R17 sources',len(rows),'/',len(names),'errors',len(errors),flush=True)
    report={'total':len(names),'available':len(rows),'rows':rows,'errors':errors,'status':'BLOCKED','limitations':'Fixed archived R17 recipe only. No neural inference, training, fitting, or current GFS. Historical source order and float32 preserved. Legacy FULL files without test_times.npy assume the original test.npz row order, as in the original exporter; aggregate parity checks the assumption.'}
    if not errors:
        y=combine(P,ev,regimes(X,float(plan['threshold']))[ix],z,w,b);pred=y[ti,rr,cc].astype(np.float64);diff=pred-ref[VARS].to_numpy(dtype=np.float64);mx=np.max(np.abs(diff),axis=0);rms=np.sqrt(np.mean(diff**2,axis=0))
        # Original export used 5 decimal places. Allow half a decimal unit plus floating point epsilon in float64.
        passed=bool(np.max(mx)<=5.001e-6)
        report.update(status='FIXED_R17_RECIPE_PARITY' if passed else 'REVIEW_DIFFERENCE',max_abs=mx.tolist(),rms=rms.tolist(),tolerance=5.001e-6,hours=len(ev),records=len(sample))
    path=out/'r17_recipe_report.json';path.write_text(json.dumps(report,indent=2),encoding='utf-8');print('R17 RESULT',json.dumps({k:v for k,v in report.items() if k not in ('rows','errors')}),flush=True);print('REPORT',path,flush=True)
    return report['status']=='FIXED_R17_RECIPE_PARITY'

def selftest():
    ts=np.array(['2024070200','2024070203','2024070206']);X=np.zeros((3,17,13,4),np.float32);X[1,...,2]=-2;X[2,...,2]=2
    reg=regimes(X,1);require(np.array_equal(reg,[0,3,2]),'regime')
    z=np.zeros((70,35),int);z[:,12:24]=1;z[:,24:]=2;w=np.zeros((4,8,3,4,2));w[...,0]=.75;w[...,1]=.25;b=np.zeros(w.shape[:-1]);b[3,1,1,2]=1
    p=np.full((3,70,35,4),4,np.float32);q=np.full_like(p,8);r=combine([p,q],ts,reg,z,w,b);want=np.full_like(p,5);want[1,:,12:24,2]=6
    require(np.array_equal(r,want),'blend');require(np.array_equal(Selected(p,[0,2])[np.array([1])],p[[2]]),'subset');print('SELFTEST OK: original FP32 mixture, regime, elevation, UTC, source selection')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--selftest',action='store_true');ap.add_argument('--ml',type=Path);ap.add_argument('--plan',type=Path);ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.selftest:selftest()
    else:
        require(all((a.ml,a.plan,a.out)),'--ml --plan --out required');raise SystemExit(0 if audit(a) else 2)
