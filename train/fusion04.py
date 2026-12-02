"""Train four FULL specialists, then export two fixed blends. No uploads."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'train/runs'; PLAN=json.loads((ROOT/'train/fusion04_recipe.json').read_text()); V=['RH','T','U','V']
GROUPS=(('moe','stweighted45'),('warp','dual'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def tasks():
    from ronda_data03 import config
    for fam,mode in GROUPS:
        for seed in (0,1):
            _,c=config(fam,mode,seed,0,8,4); n=f'full_data03_{fam}_{mode}_s{seed}'; c[2]=str(ROOT/'train/exp_fusion04_full.py'); c[c.index('--name')+1]=n
            k=c.index('--fold'); del c[k:k+2]; c+=['--full']
            if '--distill_r10' in c:c[c.index('--distill_r10')+1]='train/runs/maestro_ffull.npy'
            yield n,c

def bases():
    result={}
    for label,r in PLAN['variants'].items():
        p=RUNS/r['base_file']
        if not p.is_file() or sha(p)!=r['base_sha256']:raise ValueError(f'Referencia FUSION03{label} ausente o SHA256 distinto: {p}')
        result[label]=p
    return result

def load_pred(folder,t):
    for f in ('DONE','args.json','result.json','model.pt','stats.npz','test_pred.npy','test_times.npy'):
        if not (folder/f).is_file():raise FileNotFoundError(folder/f)
    a=json.loads((folder/'args.json').read_text()); r=json.loads((folder/'result.json').read_text()); fam='moe' if '_moe_' in folder.name else 'warp'; mode='stweighted45' if fam=='moe' else 'dual'
    expected=dict(name=folder.name,full=True,arch_r6=fam,data01=mode,seed=int(folder.name[-1]),bs=8,predict_bs=8,threads=4,epochs=22 if fam=='moe' else 45,ssl_epochs=0 if fam=='moe' else 8,width=48 if fam=='moe' else 64,scale_heads=fam=='warp',vw=[0,0,1,1] if fam=='moe' else [1,1,1,1],robust_r17='recent' if fam=='moe' else 'none',swa_from=12 if fam=='moe' else 16,lr=.0015 if fam=='moe' else .0009,msloss_r10=0. if fam=='moe' else .2)
    for k,v in expected.items():
        if a.get(k)!=v:raise ValueError(f'{folder.name}: {k} no coincide {a.get(k)} != {v}')
    if r.get('protocol')!='full' or r.get('args')!=a or r.get('test_hours')!=len(t):raise ValueError(f'FULL incompatible: {folder}')
    if not np.array_equal(np.load(folder/'test_times.npy',allow_pickle=False).astype(str),t):raise ValueError(f'Timestamps: {folder}')
    p=np.load(folder/'test_pred.npy',mmap_mode='r',allow_pickle=False)
    if p.shape!=(len(t),70,35,4) or not np.isfinite(p).all() or np.any((p[...,0]<0)|(p[...,0]>100)):raise ValueError(f'Prediccion invalida: {folder}')
    return p

def export():
    import pandas as pd
    basepaths=bases(); t=np.load(ROOT/'data/test.npz')['times'].astype(str); assert len(t)==792 and len(set(t))==len(t)
    sample=pd.read_csv(ROOT/'data/sample_submission.csv',dtype={'id':str}); assert len(sample)==646800 and sample.id.is_unique
    ids=sample.id.str.split('_',expand=True); idx={s:i for i,s in enumerate(t)}; ti=ids[0].map(idx).to_numpy(); rr=ids[1].astype(int).to_numpy();cc=ids[2].astype(int).to_numpy();assert np.isfinite(ti).all() and (rr>=0).all() and (rr<70).all() and (cc>=0).all() and (cc<35).all();ti=ti.astype(int);assert np.all(np.array([int(s[-2:]) for s in ids[0]])%3==0)
    pred=np.empty((len(sample),4),np.float64)
    for fam,mode,sl in [('warp','dual',slice(0,3)),('moe','stweighted45',slice(3,4))]:
        pred[:,sl]=sum(load_pred(RUNS/f'full_data03_{fam}_{mode}_s{s}',t)[ti,rr,cc,sl].astype(np.float64)*.5 for s in (0,1))
    for label,r in PLAN['variants'].items():
        b=pd.read_csv(basepaths[label],dtype={'id':str});assert list(b.columns)==['id']+V and b.id.equals(sample.id);bval=b[V].to_numpy(dtype=np.float64);assert np.isfinite(bval).all()
        a=np.asarray(r['weights']);p=(1-a)*bval+a*pred;p[:,0]=np.clip(p[:,0],0,100);assert np.isfinite(p).all();out=RUNS/f'submission_burrosmx_fusion04{label.lower()}.csv';tmp=out.with_suffix('.tmp');frame=pd.DataFrame(p,columns=V);frame.insert(0,'id',b.id);frame.to_csv(tmp,index=False,float_format='%.8f');os.replace(tmp,out);print(out,sha(out),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');p.add_argument('--submission',action='store_true');p.add_argument('--min-ram',type=float,default=6);a=p.parse_args()
    if a.submission:return export()
    q=list(tasks());print('FUSION04 FULL:',len(q),flush=True)
    if a.dry_run:
        for n,c in q:print(subprocess.list2cmdline(c))
        return
    import torch,psutil
    if not torch.cuda.is_available():raise RuntimeError('CUDA no disponible')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip();assert branch.startswith('ml/'),'No ejecutar en rama SAR'
    for f in ('train.npz','static.npz','test.npz','sample_submission.csv'):assert (ROOT/'data'/f).is_file(),f
    bases()
    old=json.loads((RUNS/'full_r17_robust_moe_wind_unet_recent_s0/args.json').read_text());teacher=old['distill_r10'];assert old['full'] and teacher and 'full' in teacher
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
        load_pred(d,t);print('FIN',n,'OK',round((time.monotonic()-start)/60,2),'min',flush=True)
    print('4 FULL completos. Ejecutar --submission por separado.',flush=True)
if __name__=='__main__':main()
