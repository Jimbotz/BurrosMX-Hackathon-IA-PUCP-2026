"""DATA05 serial pilot and temporal stress tests. Never opens test or uploads."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from ronda_data01 import config as old_config
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs'
FOLDS={0:('2024061600','2024070100'),1:('2024060100','2024061600'),2:('2024051600','2024060100'),4:('2024040100','2024041600'),6:('2024050100','2024051600')}
# family, normalization, valid outputs, paired reference
REG={
'warp_fp32':('warp','dual',(0,1,2,3),'warp_dual'),
'warp_pcgrad':('warp','dual',(0,1,2,3),'warp_fp32'),
'warp_thermo':('warp','dual',(0,1),'warp_dual'),
'warp_temp':('warp','dual',(1,),'warp_dual'),
'warp_ssl4':('warp','dual',(0,1,2,3),'warp_dual'),
'warp_ssl16':('warp','dual',(0,1,2,3),'warp_dual'),
'warp_branches':('warp','dual',(0,1,2,3),'warp_dual'),
'moe_weak':('moe','spacetime',(2,3),'moe_spacetime'),
'moe_weakmatched':('moe','spacetime',(2,3),'moe_weak'),
'moe_weakoof':('moe','spacetime',(2,3),'moe_weakmatched'),
'moe_weightedv':('moe','stweighted45',(3,),'moe_stweighted45'),
'moe_plain':('moe','spacetime',(2,3),'moe_spacetime'),
'warp_dual':('warp','dual',(0,1,2,3),None), # additional-fold control
}
PILOT=[v for v in REG if v!='warp_dual']
TEMP=['warp_dual','warp_fp32','warp_pcgrad','warp_thermo','warp_branches']
VARS=('RH','T','U','V')
def replace(c,k,v):c[c.index(k)+1]=str(v)
def remove(c,k,n=1):i=c.index(k);del c[i:i+n]
def config(v,seed,fold,bs,threads):
    family,mode,mask,baseline=REG[v];_,c=old_config(family,mode,seed,fold,bs,threads)
    n=f'data05_{v}_s{seed}_f{fold}';c[2]=str(ROOT/'train/exp_data05.py');replace(c,'--name',n)
    if v in ('warp_fp32','warp_pcgrad'):remove(c,'--amp')
    if v=='warp_pcgrad':c+=['--pcgrad']
    if v in ('warp_thermo','warp_temp'):c+=['--vw']+['1' if j in mask else '0' for j in range(4)]
    if v in ('warp_ssl4','warp_ssl16'):replace(c,'--ssl_epochs',4 if v=='warp_ssl4' else 16)
    if v=='warp_branches':c+=['--dual_encoder']
    if v in ('moe_weak','moe_weakmatched','moe_weakoof'):replace(c,'--distill_alpha',.7)
    if v in ('moe_weakmatched','moe_weakoof'):
        replace(c,'--distill_r10',f'train/runs/r16_{"matched" if v=="moe_weakmatched" else "oof_moe"}_f{fold}.npy');c+=['--partial_teacher']
    if v=='moe_weightedv':i=c.index('--vw');c[i+1:i+5]=['0','0','0','1']
    if v=='moe_plain':remove(c,'--distill_r10',2);remove(c,'--distill_alpha',2)
    return n,c

def complete(n):return all((RUNS/n/x).is_file() for x in ('DONE','args.json','result.json','val_pred.npy','val_times.npy','stats.npz','model.pt'))
def partition(t,f):
    lo,hi=FOLDS[f];return (t>=lo)&(t<hi)
def reference(v,s,f):
    ref=REG[v][3]
    if ref is None:return None
    if ref=='warp_dual' and f in (0,1,2):return f'data03_warp_dual_s{s}_f{f}'
    if ref=='moe_spacetime':return f'data01_moe_spacetime_s{s}_f{f}'
    if ref=='moe_stweighted45':return f'data03_moe_stweighted45_s{s}_f{f}'
    return f'data05_{ref}_s{s}_f{f}'

def summary():
    import numpy as np,pandas as pd
    from adaptativo_r14 import regimes,REF
    with np.load(ROOT/'data/train.npz') as tr:t=tr['times'].astype(str);Y=tr['Y'];X=tr['X']
    q=json.loads((RUNS/'r14_pre_plan.json').read_text())['threshold'];rg=regimes(X,q);rows=[];pairs=[];cache={};missing=[]
    def metrics(n,f):
        if n in cache:return cache[n]
        a=json.loads((RUNS/n/'args.json').read_text());assert a['fold']==f and not a['full'] and not a['legacy'],n
        v=partition(t,f);tv=np.load(RUNS/n/'val_times.npy',allow_pickle=False).astype(str);p=np.load(RUNS/n/'val_pred.npy',allow_pickle=False)
        assert np.array_equal(tv,t[v]) and p.shape==Y[v].shape and np.isfinite(p).all(),n
        sel=np.asarray([int(x[-2:])%3==0 for x in tv]);like=sel&(rg[v]==3);e=p-Y[v]
        def rm(m):return np.sqrt(np.mean(e[m]**2,axis=(0,1,2),dtype=np.float64)) if m.any() else np.full(4,np.nan)
        cache[n]=(rm(sel),rm(like),int(sel.sum()),int(like.sum()));return cache[n]
    for d in sorted(RUNS.glob('data05_*_s*_f*')):
        n=d.name
        if not complete(n):continue
        v=n[len('data05_'):].rsplit('_s',1)[0];a=json.loads((d/'args.json').read_text());f=a['fold'];s=a['seed'];family,mode,mask,_=REG[v];m=list(mask);r,l,ne,nl=metrics(n,f)
        score=lambda x:float(1-(x[m]/REF[m]).mean())
        row=dict(name=n,variant=v,family=family,mode=mode,mask=' '.join(VARS[j] for j in m),seed=s,fold=f,score_mask=score(r),like_mask=score(l),n_eval=ne,n_like=nl,**dict(zip(VARS,r)))
        rows.append(row);ref=reference(v,s,f)
        if ref and complete(ref):
            rr,ll,_,_=metrics(ref,f);pairs.append({**row,'baseline':ref,'delta_mask':score(r)-score(rr),'delta_like':score(l)-score(ll),**{'delta_'+VARS[j]:(rr[j]-r[j])/REF[j] for j in m}})
        elif ref:missing.append((n,ref))
    if rows:pd.DataFrame(rows).to_csv(RUNS/'data05_individual.csv',index=False)
    if pairs:
        d=pd.DataFrame(pairs);d.to_csv(RUNS/'data05_paired.csv',index=False);print(d.groupby(['variant','fold'])[['delta_mask','delta_like']].agg(['mean','count']).round(6).to_string())
    if missing:print('Comparaciones pendientes (falta control):',missing,flush=True)
    print('Completas DATA05:',len(rows),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','temporal'],default='pilot');p.add_argument('--variants',nargs='+',choices=list(REG));p.add_argument('--folds',nargs='+',type=int,choices=list(FOLDS));p.add_argument('--seeds',nargs='+',type=int,choices=[0,1],default=[0]);p.add_argument('--bs',type=int,default=8);p.add_argument('--threads',type=int,default=4);p.add_argument('--min-ram',type=float,default=6);p.add_argument('--hours',type=float,default=24);p.add_argument('--dry-run',action='store_true');p.add_argument('--resumen',action='store_true');a=p.parse_args()
    if a.resumen:return summary()
    vv=a.variants or (PILOT if a.stage=='pilot' else TEMP);ff=a.folds or ([2,1] if a.stage=='pilot' else [4,6])
    if any(REG[v][0]=='moe' for v in vv) and any(f in (4,6) for f in ff):raise ValueError('No se permiten MoE en folds extra: maestros no auditados')
    tasks=[config(v,s,f,a.bs,a.threads) for v in vv for s in a.seeds for f in ff];print('DATA05 tareas:',len(tasks),flush=True)
    if a.dry_run:
        for n,c in tasks:print(n,subprocess.list2cmdline(c))
        return
    import torch,psutil,numpy as np
    if not torch.cuda.is_available():raise RuntimeError('CUDA no disponible')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if not branch.startswith('ml/'):raise RuntimeError('Usar worktree ml/')
    for file in ('data/train.npz','data/static.npz','train/runs/r14_pre_plan.json'):
        if not (ROOT/file).is_file():raise FileNotFoundError(file)
    for n,c in tasks:
        if '--distill_r10' in c and not (ROOT/c[c.index('--distill_r10')+1]).is_file():raise FileNotFoundError(c[c.index('--distill_r10')+1])
    # R16 matched and cross-fit teacher coverage must be identical.
    if any(v in ('moe_weakmatched','moe_weakoof') for v in vv):
        for f in ff:
            aa=np.load(RUNS/f'r16_matched_f{f}.npy',mmap_mode='r');bb=np.load(RUNS/f'r16_oof_moe_f{f}.npy',mmap_mode='r')
            if aa.shape!=bb.shape or not np.array_equal(np.isfinite(aa[:,0,0,0]),np.isfinite(bb[:,0,0,0])):raise ValueError('Cobertura de maestros diferente')
    deadline=time.monotonic()+a.hours*3600
    for i,(n,c) in enumerate(tasks,1):
        if complete(n):
            old=json.loads((RUNS/n/'args.json').read_text());assert old['bs']==a.bs and old['threads']==a.threads,'batch/hilos cambiados';print('OMITIDO',n,flush=True);continue
        if time.monotonic()>=deadline:break
        while psutil.virtual_memory().available<a.min_ram*1024**3:
            if time.monotonic()>=deadline:return summary()
            print('RAM baja, esperando',flush=True);time.sleep(20)
        d=RUNS/n;d.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env.update({k:str(a.threads) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')});print(f'[{i}/{len(tasks)}] INICIO {n}',flush=True);t0=time.monotonic()
        with (d/'console.log').open('a',encoding='utf8') as log:
            log.write('\n'+repr(c)+'\n');log.flush();r=subprocess.run(c,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if r.returncode or not complete(n):raise RuntimeError(f'{n} ERROR {r.returncode}; revisar {d/"console.log"}')
        print(f'FIN {n} OK {(time.monotonic()-t0)/60:.2f} min',flush=True)
    print('Pendientes:',sum(not complete(n) for n,c in tasks),flush=True);summary()
if __name__=='__main__':main()
