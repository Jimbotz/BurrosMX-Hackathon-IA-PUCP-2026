"""Four FULL fits, then explicit submission export. Never uploads or changes branches."""
import argparse, hashlib, json, subprocess, sys, time, os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'train/runs'; PLAN=json.loads((ROOT/'train/fusion03_recipe.json').read_text()); BASE=RUNS/'fusion01/submission_burrosmx_fusion02.csv'; V=['RH','T','U','V']
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def tasks():
    from ronda_data01 import config
    for family in ('moe','warp'):
        for seed in (0,1):
            _,c=config(family,'spacetime',seed,0,8,4); name=f'full_data01_{family}_spacetime_s{seed}';c[2]=str(ROOT/'train/exp_fusion03_full.py'); c[c.index('--name')+1]=name
            k=c.index('--fold');del c[k:k+2];c+=['--full']
            if '--distill_r10' in c:c[c.index('--distill_r10')+1]='train/runs/maestro_ffull.npy' # resolved from successful R17 full args at execution
            yield name,c

def load_pred(folder,t):
    for f in ('DONE','args.json','result.json','model.pt','stats.npz','test_pred.npy','test_times.npy'):
        if not (folder/f).is_file():raise FileNotFoundError(folder/f)
    a=json.loads((folder/'args.json').read_text()); assert a['full'] and a['data01']=='spacetime' and a['name']==folder.name
    family='moe' if '_moe_' in folder.name else 'warp'
    assert a['arch_r6']==family and a['seed']==int(folder.name[-1]) and a['bs']==8 and a['threads']==4
    assert a['vw']==([0,0,1,1] if family=='moe' else [1,1,1,1]) and a['scale_heads']==(family=='warp')
    assert a['epochs']==(22 if family=='moe' else 45) and a['ssl_epochs']==(0 if family=='moe' else 8)
    assert np.array_equal(np.load(folder/'test_times.npy',allow_pickle=False).astype(str),t),folder
    p=np.load(folder/'test_pred.npy',allow_pickle=False);assert p.shape==(len(t),70,35,4) and np.isfinite(p).all() and np.all((p[...,0]>=0)&(p[...,0]<=100)),folder
    return p

def export():
    import pandas as pd
    assert sha(BASE)==PLAN['base_sha256'], 'FUSION02 SHA256 no coincide'
    t=np.load(ROOT/'data/test.npz')['times'].astype(str); assert len(set(t))==len(t)
    sample=pd.read_csv(ROOT/'data/sample_submission.csv',dtype={'id':str}); b=pd.read_csv(BASE,dtype={'id':str}); assert list(b.columns)==['id']+V and b.id.equals(sample.id) and b.id.is_unique and len(b)==646800
    idx={s:i for i,s in enumerate(t)}; ids=b.id.str.split('_',expand=True); ti=ids[0].map(idx).to_numpy(); rr=ids[1].astype(int).to_numpy();cc=ids[2].astype(int).to_numpy(); assert np.isfinite(ti).all() and (rr>=0).all() and (rr<70).all() and (cc>=0).all() and (cc<35).all(); ti=ti.astype(int);assert np.all(np.array([int(s[-2:]) for s in ids[0]])%3==0)
    bval=b[V].to_numpy(dtype=np.float64); assert np.isfinite(bval).all(); pred=np.empty_like(bval)
    for family,sl in [('warp',slice(0,2)),('moe',slice(2,4))]:
        pred[:,sl]=sum(load_pred(RUNS/f'full_data01_{family}_spacetime_s{s}',t)[ti,rr,cc,sl].astype(np.float64)*.5 for s in (0,1))
    for label,v in PLAN['variants'].items():
        a=np.asarray(v['weights']); p=bval*(1-a)+pred*a;p[:,0]=np.clip(p[:,0],0,100); assert np.isfinite(p).all();out=RUNS/f'submission_burrosmx_{label}.csv';tmp=out.with_suffix('.tmp'); frame=pd.DataFrame(p,columns=V);frame.insert(0,'id',b.id);frame.to_csv(tmp,index=False,float_format='%.8f');os.replace(tmp,out);print(out,sha(out),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');p.add_argument('--submission',action='store_true');p.add_argument('--min-ram',type=float,default=6);a=p.parse_args()
    if a.submission:return export()
    q=list(tasks());print('FUSION03 FULL:',len(q),flush=True)
    if a.dry_run:
        for n,c in q:print(subprocess.list2cmdline(c))
        return
    import torch,psutil
    if not torch.cuda.is_available():raise RuntimeError('CUDA no disponible')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip();assert branch.startswith('ml/')
    for f in ('train.npz','static.npz','test.npz','sample_submission.csv'):assert (ROOT/'data'/f).is_file(),f
    assert sha(BASE)==PLAN['base_sha256'],'FUSION02 base no coincide'
    # Derive the full teacher filename from actual successful R17 full args, not from a guess.
    old=json.loads((RUNS/'full_r17_robust_moe_wind_unet_recent_s0/args.json').read_text());teacher=old['distill_r10']; assert old['full'] and teacher and 'full' in teacher
    teach=np.load(ROOT/teacher,mmap_mode='r',allow_pickle=False);y=np.load(ROOT/'data/train.npz')['Y'];assert teach.shape==y.shape and np.isfinite(teach).all(),'Maestro FULL incompleto';del teach,y
    t=np.load(ROOT/'data/test.npz')['times'].astype(str)
    for n,c in q:
        if '--distill_r10' in c:c[c.index('--distill_r10')+1]=teacher
        d=RUNS/n
        if (d/'DONE').exists():load_pred(d,t);print('OMITIDO',n,flush=True);continue
        while psutil.virtual_memory().available<a.min_ram*1024**3:print('RAM baja, esperando',flush=True);time.sleep(20)
        d.mkdir(parents=True,exist_ok=True);print('INICIO',n,flush=True);start=time.monotonic();env=os.environ.copy();env.update({k:'4' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')})
        with (d/'console.log').open('a',encoding='utf8') as log:
            log.write('\n'+repr(c)+'\n');log.flush();subprocess.run(c,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        load_pred(d,t); print('FIN',n,'OK',round((time.monotonic()-start)/60,2),'min',flush=True)
    print('4 FULL completos. Ejecutar --submission por separado.',flush=True)
if __name__=='__main__':main()
