"""STACK25: CPU-only convex blending of existing NIGHT24 / FULL20 predictions.
Copy into ML/night24; no training, S3 requests, or Kaggle uploads.
Weights selected from historical validation labels only. Existing submissions untouched.
"""
import argparse, json, zipfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

FOLDS=(6,2,1,0)
FAMILIES=(('cloudA','uv192_oro'),('cloudA','uv192_oro_grad'),('cloudA','uv192_oro_ridge'),('cloudA','uv192_phys'),('cloudB','uv192_convnext'),('cloudB','uv192_grad'),('cloudB','uv192_grad_speed'),('local','uv128_ctrl'),('local','uv128_grad'),('local','uv128_ridge'))
NAMES=['FUSION12_or_proxy_UV','FULL20_UV256']+[g for _,g in FAMILIES]
N=len(NAMES)
SCALE=np.array([2.6776,2.0876],dtype=np.float64)
BASE_SHA='361d714a871681427dadd43ecd5046caa36c8a8c0e8ae2e94b59e3fdbeeffcf6'
RH_SHA='ae2aa5caa97cff24f3015eb3fef18dbccb0d765efc7719b6b61b3530813f1768'
CHAMP_SHA='fa8348ee265c55fc829ce45c535e3e0b9deb5d8c5e62d22a0ba2d5b6686eec84'
CAMPAIGN='night24-20261206T071143Z535e9'
EXPECTED={0:0.0007915090279382309,1:0.0015503456442852448,2:0.0019578320882689404,6:0.0011828010787684473}

def require(ok,msg):
    if not ok: raise RuntimeError(str(msg))

def recipe(total, members=None, uvshare=.30, focus_fraction=1.):
    """Convex weights, shared U/V. total is the NIGHT24 mass."""
    idx=list(range(2,N)) if members is None else [NAMES.index(m) for m in members]
    w=np.zeros(N,dtype=np.float64)
    w[:2]=(1-total)*np.array([1-uvshare,uvshare])
    w[2:]+=total*(1-focus_fraction)/(N-2)
    w[idx]+=total*focus_fraction/len(idx)
    return np.tile(w,(2,1))

PRIOR=recipe(.30)
BASE=recipe(0.)

def gram(preds,y):
    """Normalized residual Gram, exact MSE for any convex mixture."""
    y=np.asarray(y,dtype=np.float64)
    require(y.shape[-1]==2 and len(preds)==N,'bad Gram input')
    g=np.empty((2,N,N),dtype=np.float64)
    for c in range(2):
        r=np.stack([(np.asarray(p[...,c],dtype=np.float64)-y[...,c]).ravel()/SCALE[c] for p in preds],axis=1)
        g[c]=r.T@r/r.shape[0]
    require(np.isfinite(g).all(),'invalid Gram')
    return g

def err(g,w):
    return float(np.sqrt(np.maximum(np.einsum('vi,vij,vj->v',w,g,w),0)).sum()/4)

def improvement(g,w):
    return err(g,PRIOR)-err(g,w)

def eval_weights(gs,w):
    require(w.shape==(2,N) and np.isfinite(w).all() and w.min()>=-1e-9 and np.allclose(w.sum(axis=1),1,atol=1e-8),'nonconvex weights')
    return {str(f):improvement(gs[f],w) for f in FOLDS}

def fit(gs,folds,independent=False,robust=False):
    """Fixed constraints, regularization and objective. No test or public score input."""
    folds=tuple(folds); k=2 if independent else 1
    x0=PRIOR[:k].ravel().copy()
    def expand(x):
        w=x.reshape(k,N)
        return w if independent else np.repeat(w,2,axis=0)
    def objective(x):
        w=expand(x)
        ds=np.array([improvement(gs[f],w) for f in folds]); loss=-ds.mean()
        if robust:
            # A smooth worst-fold penalty, with fixed scale.
            tau=.0005
            loss=.65*loss+.35*tau*(logsumexp(-ds/tau)-np.log(len(ds)))
        loss+=.002*np.mean(np.sum((w-PRIOR)**2,axis=1))
        if independent:loss+=.001*np.sum((w[0]-w[1])**2)
        return float(loss*1e4)
    bounds=[(0.,1.),(0.,.60)]+[(0.,.25)]*(N-2)
    cons={'type':'eq','fun':lambda x:x.reshape(k,N).sum(axis=1)-1}
    res=minimize(objective,x0,method='SLSQP',bounds=bounds*k,constraints=cons,options={'maxiter':250,'ftol':1e-10})
    require(res.success and np.isfinite(res.x).all(),f'optimizer failure: {res.message}')
    w=np.clip(expand(res.x),0,None); w/=w.sum(axis=1,keepdims=True)
    return w

def rank_recipes(gs):
    candidates=[]
    def add(name,w,kind,transfer=None):
        d=eval_weights(gs,w); mean=float(np.mean(list(d.values()))); recent=(d['0']+d['1'])/2; worst=min(d.values())
        gate=transfer is None or (min(transfer.values())>=-.0002 and np.mean(list(transfer.values()))>=.0001)
        strong=bool(gate and worst>0 and mean>=.00015 and recent>=.0001)
        moderate=bool(gate and worst>=-.0002 and mean>=.0003 and recent>=.00015)
        candidates.append(dict(name=name,kind=kind,weights=w.tolist(),deltas_vs_night24=d,mean_all=mean,mean_recent=recent,worst=worst,transfer=transfer,strong=strong,moderate=moderate))
    add('night24_02_reference',PRIOR,'reference')
    focus=['uv128_ridge','uv192_oro_ridge','uv192_convnext']
    for w in (.40,.45,.50,.60):add(f'global{int(w*100)}',recipe(w),'fixed')
    for w in (.30,.45,.60):
        add(f'ridge_conv_{int(w*100)}',recipe(w,focus),'fixed')
        add(f'global_focus_{int(w*100)}',recipe(w,focus,focus_fraction=.5),'fixed')
    for uv in (.15,.45,.60):add(f'global45_baseuv{int(uv*100)}',recipe(.45,uvshare=uv),'fixed')
    for independent in (False,True):
        tag='uv_separate' if independent else 'uv_shared'
        try:
            w=fit(gs,(6,2),independent,True)
            transfer={str(f):improvement(gs[f],w) for f in (1,0)}
            add('may_transfer_'+tag,w,'fit_may',transfer)
        except Exception as e: print('FIT SKIPPED',tag,'May',repr(e),flush=True)
        try:
            # Leave-one-fold-out is a descriptive stability test, not pristine CV:
            # all folds were repeatedly used in the earlier project.
            transfer={str(f):improvement(gs[f],fit(gs,[j for j in FOLDS if j!=f],independent,True)) for f in FOLDS}
            w=fit(gs,FOLDS,independent,True)
            add('robust_all_'+tag,w,'fit_all_reused_folds',transfer)
        except Exception as e: print('FIT SKIPPED',tag,'robust',repr(e),flush=True)
    candidates.sort(key=lambda r:(r['strong'],r['moderate'],r['mean_all']+.5*r['worst']+.25*r['mean_recent']),reverse=True)
    selected=[]
    for r in candidates:
        if not (r['strong'] or r['moderate']):continue
        if not r['strong'] and any(not q['strong'] for q in selected):continue
        if r['kind']=='fit_all_reused_folds' and any(q['kind']=='fit_all_reused_folds' for q in selected):continue
        w=np.array(r['weights'])
        if any(np.mean(np.abs(w-np.array(q['weights'])).sum(axis=1))<.12 for q in selected):continue
        selected.append(r)
        if len(selected)==3:break
    return candidates,selected

def combine(preds,w):
    p=np.zeros(np.shape(preds[0]),dtype=np.float64)
    for i,v in enumerate(preds):p+=np.asarray(v,dtype=np.float64)*w[:,i]
    return p

def selftest():
    rng=np.random.default_rng(25); gs={}
    for f in FOLDS:
        y=rng.normal(size=(5,7,9,2)); ps=[y+rng.normal(size=y.shape)*(.5 if i>=2 else 1.2) for i in range(N)]
        g=gram(ps,y); gs[f]=g
        w=recipe(.45); p=combine(ps,w)
        direct=np.sqrt(np.mean(((p-y)/SCALE)**2,axis=(0,1,2))).sum()/4
        require(abs(direct-err(g,w))<1e-12,'Gram/direct mismatch')
    rows,selected=rank_recipes(gs)
    require(len(rows)>=14,'fixed recipes missing')
    require(any(r['kind']=='fit_may' for r in rows),'May optimization missing')
    require(any(r['kind']=='fit_all_reused_folds' for r in rows),'robust optimization missing')
    print('SELFTEST OK',len(rows),'recipes',len(selected),'selected',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ml',type=Path);ap.add_argument('--aws',type=Path);ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    if a.selftest:selftest();return
    require(a.ml and a.aws,'--ml and --aws required')
    root=a.ml.resolve();h=root/'night24';sys.path.insert(0,str(h))
    import night24_common as common
    require(common.H==h,'unexpected NIGHT24 module')
    out=root/'STACK25_audit';out.mkdir(exist_ok=True)
    audit=root/'NIGHT24_audit';cache=a.aws.resolve()/'night24'/'predictions'/CAMPAIGN
    require(json.loads((audit/'collection_errors.json').read_text())==[],'NIGHT24 collection errors')
    manifest=json.loads((audit/'candidates.json').read_text());champ=next(r for r in manifest['candidates'] if r['file']=='submission_night24_02.csv')
    require(manifest['base_sha256']==BASE_SHA and champ['sha256']==CHAMP_SHA and champ['weight']==.3 and sorted(map(tuple,champ['members']))==sorted(FAMILIES),'wrong champion manifest')
    cv=common.preflight(root/'data')
    for fn,s in common.M['refs'].items():require(common.sha(h/fn)==s,f'reference hash: {fn}')
    paths={'base':root/'FULL20_candidates/submission_full20_rh30_uv30.csv','rh':root/'FULL20_candidates/submission_full20_rh30.csv','champ':audit/'submission_night24_02.csv'}
    for k,s in [('base',BASE_SHA),('rh',RH_SHA),('champ',CHAMP_SHA)]:require(common.sha(paths[k])==s,f'CSV hash mismatch {paths[k]}')
    require(common.sha(root/'data/sample_submission.csv')==common.M['data']['sample_submission.csv'],'sample hash mismatch')
    rows=pd.read_csv(audit/'all_runs.csv',dtype={'fold':str,'name':str,'compact_sha256':str});require(rows.name.is_unique,'duplicate run names')
    rr=rows.set_index('name').to_dict('index'); verified=[]
    def load(lane,fam,seed,fold,times):
        name=f'night24_{lane}_{fam}_s{seed}_f{fold}';require(name in rr and rr[name]['status']=='ok',f'missing successful run {name}')
        p=(h/'train/runs'/name if lane=='local' else cache/lane/name)/'compact.npz'
        require(p.is_file(),f'Missing cached compact: {p}. Do not retrain; recover the file from the previous campaign.')
        require(common.sha(p)==rr[name]['compact_sha256'],f'compact hash mismatch: {p}')
        with np.load(p,allow_pickle=False) as z:tt=z['times'].astype(str);uv=z['uv'].astype(np.float64)
        require(np.array_equal(tt,times) and uv.shape==(len(times),70,35,2) and np.isfinite(uv).all(),f'bad prediction {name}')
        verified.append({'name':name,'sha256':rr[name]['compact_sha256']});return uv
    def family_preds(f,times):
        return [(load(l,g,0,f,times)+load(l,g,1,f,times))*.5 for l,g in FAMILIES]
    gs={}
    for f in FOLDS:
        ts,ev,y,b,s=cv[f];times=ts[ev]; b=b[...,2:4].astype(np.float64)
        with np.load(h/('fusion12_ref.npz' if f in (0,1) else 'proxy_oof.npz'),allow_pickle=False) as z:
            require(np.array_equal(z[f't{f}'].astype(str),times),f'reference times F{f}');ref=z[f'p{f}'][...,2:4].astype(np.float64)
        require(ref.shape==b.shape and np.isfinite(ref).all(),f'reference shape F{f}')
        uv256=ref+(b-ref)/.30
        g=gram([ref,uv256]+family_preds(f,times),y[...,2:4]);gs[f]=g
        observed=err(g,BASE)-err(g,PRIOR)
        require(abs(observed-EXPECTED[f])<2e-6,f'NIGHT24 champion mismatch F{f}: {observed} vs {EXPECTED[f]}')
        print('NIGHT24 VERIFIED F'+str(f),observed,flush=True)
    recipes,selected=rank_recipes(gs)
    common.atomic(out/'rankings.json',{'names':NAMES,'recipes':recipes,'selected_names':[r['name'] for r in selected],'limitations':'F2/F6 proxy; F0/F1 repeatedly used. No independent confirmation. Fit only on historical labels. May transfer and leave-one-fold-out are descriptive. No public/test score optimization.'})
    table=[]
    for r in recipes:
        table.append({k:r[k] for k in ('name','kind','mean_all','mean_recent','worst','strong','moderate')}|{f'F{f}':r['deltas_vs_night24'][str(f)] for f in FOLDS})
    pd.DataFrame(table).to_csv(out/'scores.csv',index=False)
    print(pd.DataFrame(table).to_string(index=False),flush=True)
    # Test is read only after recipe selection; never used for learning or ranking.
    with np.load(root/'data/test.npz',allow_pickle=False) as z:t=z['times'].astype(str);ts=t[np.array([int(v[-2:])%3==0 for v in t])]
    require(len(ts)==264,'bad test timestamps')
    ids=np.array([f'{t}_{i:02d}_{j:02d}' for t in ts for i in range(70) for j in range(35)])
    frames={k:pd.read_csv(p,dtype={'id':str}) for k,p in paths.items()};sample=pd.read_csv(root/'data/sample_submission.csv',dtype={'id':str})
    for k,df in list(frames.items())+[('sample',sample)]:require(list(df)==['id','RH','T','U','V'] and np.array_equal(df.id.to_numpy(),ids),f'bad IDs {k}')
    for k in frames:require(np.isfinite(frames[k][['RH','T','U','V']].to_numpy()).all(),f'nonfinite {k}')
    b=frames['base'][['U','V']].to_numpy().reshape(len(ts),70,35,2);ref=frames['rh'][['U','V']].to_numpy().reshape(b.shape);cp=frames['champ'][['U','V']].to_numpy().reshape(b.shape)
    require(np.array_equal(frames['base'][['RH','T']].to_numpy(),frames['champ'][['RH','T']].to_numpy()),'RH/T changed in champion')
    preds=[ref,ref+(b-ref)/.30]+family_preds('full',ts)
    require(np.max(np.abs(combine(preds,PRIOR)-cp))<2e-7,'FULL NIGHT24 reconstruction mismatch')
    print('FULL NIGHT24 VERIFIED',flush=True)
    built=[]
    for i,r in enumerate(selected,1):
        w=np.array(r['weights']);p=combine(preds,w);require(np.isfinite(p).all(),'nonfinite blend')
        df=frames['champ'].copy();df[['U','V']]=p.reshape(-1,2);dst=out/f'submission_stack25_{i:02d}.csv';tmp=dst.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');tmp.replace(dst)
        check=pd.read_csv(dst,dtype={'id':str});require(np.array_equal(check.id.to_numpy(),ids) and np.array_equal(check[['RH','T']].to_numpy(),frames['champ'][['RH','T']].to_numpy()) and np.isfinite(check[['U','V']].to_numpy()).all() and np.max(np.abs(check[['U','V']].to_numpy()-p.reshape(-1,2)))<1e-7,'written CSV mismatch')
        built.append({**r,'file':dst.name,'sha256':common.sha(dst),'rows':len(check)});print('CANDIDATE',dst,r['name'],r['deltas_vs_night24'],flush=True)
    common.atomic(out/'candidates.json',{'base_sha256':CHAMP_SHA,'names':NAMES,'candidates':built,'note':'No test fitting. Strong: positive all folds vs NIGHT24; moderate: worst >= -0.0002 and mean >= 0.0003, recent >= 0.00015. Transfer gate for learned weights. F2/F6 proxy.'})
    pd.DataFrame(verified).to_csv(out/'prediction_audit.csv',index=False)
    with zipfile.ZipFile(out/'STACK25_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ('rankings.json','scores.csv','candidates.json','prediction_audit.csv'):z.write(out/f,f)
    print('DONE',out/'STACK25_REPORT.zip','candidates',len(built),'no upload',flush=True)

if __name__=='__main__':main()
