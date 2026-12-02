"""DATA01 pilot: serial GPU, fail-fast, no automatic full or submission."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs'
MODES=('control','ridge30','ridgeall','regime30','spacetime','cycle','maskdiff')
FAMILIES=('moe','warp')
def config(family,mode,seed,fold,bs,threads):
    base='--base interp --bias_days 14 --lags -3 -2 -1 0 1 2 3 --feats vap daily wind --loss metric --amp --static_plus --init --hour_onehot'.split()
    if family=='moe':
        base+=['--arch_r6','moe','--width','48','--epochs','22','--swa_from','12','--lr','.0015','--deep_r12','unet','--distill_r10',f'train/runs/maestro_f{fold}.npy','--distill_alpha','.3','--vw','0','0','1','1','--robust_r17','recent']
    else:
        base+=['--arch_r6','warp','--width','64','--epochs','45','--swa_from','16','--lr','.0009','--wd','.0008','--ssl_epochs','8','--scale_heads','--msloss_r10','.2']
    name=f'data01_{family}_{mode}_s{seed}_f{fold}'
    return name,[sys.executable,'-u',str(ROOT/'train/exp_data01.py'),'--name',name,*base,'--data01',mode,'--seed',str(seed),'--fold',str(fold),'--bs',str(bs),'--predict_bs',str(bs),'--threads',str(threads),'--device','cuda']
def complete(n):
    return all((RUNS/n/x).is_file() for x in ('DONE','args.json','result.json','val_pred.npy','val_times.npy','stats.npz','model.pt'))
def summary():
    import numpy as np,pandas as pd
    from adaptativo_r14 import masks,hour,regimes,REF
    tr=np.load(ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];X=tr['X'];q=json.loads((RUNS/'r14_pre_plan.json').read_text())['threshold'];rg=regimes(X,q);rows=[]
    for folder in sorted(RUNS.glob('data01_*_f*')):
        if not complete(folder.name):continue
        a=json.loads((folder/'args.json').read_text());f=a['fold'];_,v,_,_=masks(t,f);tv=np.load(folder/'val_times.npy',allow_pickle=False).astype(str);P=np.load(folder/'val_pred.npy',allow_pickle=False)
        if not np.array_equal(tv,t[v]) or P.shape!=Y[v].shape or not np.isfinite(P).all():raise ValueError('invalid '+folder.name)
        sel=hour(tv)%3==0;like=sel&(rg[v]==3);err=P-Y[v];rm=np.sqrt(np.mean(err[sel]**2,axis=(0,1,2),dtype=np.float64));rl=np.sqrt(np.mean(err[like]**2,axis=(0,1,2),dtype=np.float64)) if like.any() else np.full(4,np.nan)
        mask=slice(2,4) if a['arch_r6']=='moe' else slice(None)
        rows.append(dict(name=folder.name,family=a['arch_r6'],mode=a['data01'],seed=a['seed'],fold=f,score_mask=float(1-(rm[mask]/REF[mask]).mean()),like_mask=float(1-(rl[mask]/REF[mask]).mean()),**dict(zip(('RH','T','U','V'),rm))))
    if not rows:print('No hay corridas completas');return
    d=pd.DataFrame(rows);d.to_csv(RUNS/'data01_individual.csv',index=False);b=d[d['mode']=='control'].set_index(['family','seed','fold']);pairs=[]
    for r in rows:
        key=r['family'],r['seed'],r['fold']
        if r['mode']=='control' or key not in b.index:continue
        c=b.loc[key];pairs.append({**r,'delta_mask':r['score_mask']-c['score_mask'],'delta_like':r['like_mask']-c['like_mask'],**{'delta_'+v:(c[v]-r[v])/REF[i] for i,v in enumerate(('RH','T','U','V')) if r['family']!='moe' or i>=2}})
    print('Completas DATA01:',len(d),flush=True)
    if pairs:
        z=pd.DataFrame(pairs);z.to_csv(RUNS/'data01_paired.csv',index=False);print(z.groupby(['family','mode'])[['delta_mask','delta_like']].agg(['mean','count']).round(6).to_string())
def main():
    p=argparse.ArgumentParser();p.add_argument('--families',nargs='+',choices=FAMILIES,default=list(FAMILIES));p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--folds',nargs='+',type=int,choices=range(3),default=[2,1]);p.add_argument('--seeds',nargs='+',type=int,choices=[0,1],default=[0]);p.add_argument('--bs',type=int,default=8);p.add_argument('--threads',type=int,default=4);p.add_argument('--min-ram',type=float,default=6);p.add_argument('--hours',type=float,default=24);p.add_argument('--dry-run',action='store_true');p.add_argument('--resumen',action='store_true');a=p.parse_args()
    if a.resumen:return summary()
    tasks=[config(f,m,s,k,a.bs,a.threads) for f in a.families for s in a.seeds for m in a.modes for k in a.folds];print('DATA01 tareas:',len(tasks),flush=True)
    if a.dry_run:
        for n,c in tasks:print(n,subprocess.list2cmdline(c))
        return
    import torch,psutil
    if not torch.cuda.is_available():raise RuntimeError('CUDA no disponible')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if not branch.startswith('ml/'):raise RuntimeError('Usar rama ml/ separada, no feature/sar')
    for file in ('train.npz','static.npz'):
        if not (ROOT/'data'/file).is_file():raise FileNotFoundError(file)
    for n,c in tasks:
        if '--distill_r10' in c and not (ROOT/c[c.index('--distill_r10')+1]).is_file():raise FileNotFoundError(c[c.index('--distill_r10')+1])
    deadline=time.monotonic()+a.hours*3600
    for i,(n,c) in enumerate(tasks,1):
        if complete(n):
            old=json.loads((RUNS/n/'args.json').read_text())
            if old['bs']!=a.bs or old['threads']!=a.threads:raise ValueError('Cambiar batch/hilos requiere nombre nuevo: '+n)
            print('OMITIDO',n,flush=True);continue
        if time.monotonic()>=deadline:break
        while psutil.virtual_memory().available<a.min_ram*1024**3:
            if time.monotonic()>=deadline:return summary()
            print('RAM baja, esperando',flush=True);time.sleep(20)
        d=RUNS/n;d.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env.update({k:str(a.threads) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')})
        print(f'[{i}/{len(tasks)}] INICIO {n}',flush=True);t0=time.monotonic()
        with (d/'console.log').open('a',encoding='utf8') as log:
            log.write('\n'+repr(c)+'\n');log.flush();r=subprocess.run(c,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if r.returncode or not complete(n):raise RuntimeError(f'{n} ERROR {r.returncode}; revisar {d/"console.log"}')
        print(f'FIN {n} OK {(time.monotonic()-t0)/60:.2f} min',flush=True)
    print('Pendientes:',sum(not complete(n) for n,c in tasks),flush=True);summary()
if __name__=='__main__':main()
