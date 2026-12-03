"""DATA06 local: MoE thermodynamic specialization, matched controls, CV only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ronda_data01 import config as base_config
from ronda_data05 import complete, partition

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'train/runs'
MODES = ('spacetime', 'dual')
OBJECTIVES = {'all': (1, 1, 1, 1), 'thermo': (1, 1, 0, 0), 'temp': (0, 1, 0, 0)}
VARS = ('RH', 'T', 'U', 'V')


def config(mode, objective, seed, fold, bs, threads):
    _, cmd = base_config('moe', mode, seed, fold, bs, threads)
    name = f'data06_moe_{mode}_{objective}_s{seed}_f{fold}'
    cmd[2] = str(ROOT / 'train/exp_data05.py')
    cmd[cmd.index('--name') + 1] = name
    i = cmd.index('--vw')
    cmd[i+1:i+5] = [str(v) for v in OBJECTIVES[objective]]
    return name, cmd


def checked_args(name, mode, objective, seed, fold, bs, threads):
    a = json.loads((RUNS/name/'args.json').read_text())
    expected = dict(name=name, arch_r6='moe', data01=mode, seed=seed, fold=fold,
                    bs=bs, threads=threads, full=False, legacy=False, amp=True,
                    robust_r17='recent', distill_alpha=.3,
                    distill_r10=f'train/runs/maestro_f{fold}.npy',
                    vw=list(OBJECTIVES[objective]), epochs=22, swa_from=12, width=48,
                    deep_r12='unet', pcgrad=False, dual_encoder=False)
    for k, v in expected.items():
        if a.get(k) != v:
            raise ValueError(f'{name}: {k}={a.get(k)!r}, expected {v!r}')
    return a


def summary():
    import numpy as np
    import pandas as pd
    from adaptativo_r14 import regimes, REF
    with np.load(ROOT/'data/train.npz') as tr:
        t = tr['times'].astype(str); y = tr['Y']; x = tr['X']
    threshold = json.loads((RUNS/'r14_pre_plan.json').read_text())['threshold']
    rg = regimes(x, threshold)
    rows, cache = [], {}
    for d in sorted(RUNS.glob('data06_moe_*_s*_f*')):
        if not d.is_dir() or not complete(d.name):
            continue
        parts = d.name.split('_')
        if len(parts) != 6:
            raise ValueError(d.name)
        _, _, mode, obj, ss, ff = parts
        s, f = int(ss[1:]), int(ff[1:])
        a = json.loads((d/'args.json').read_text())
        checked_args(d.name, mode, obj, s, f, a['bs'], a['threads'])
        v = partition(t, f)
        tv = np.load(d/'val_times.npy', allow_pickle=False).astype(str)
        p = np.load(d/'val_pred.npy', allow_pickle=False)
        if not np.array_equal(tv, t[v]) or p.shape != y[v].shape or not np.isfinite(p).all():
            raise ValueError(f'Invalid validation: {d.name}')
        sel = np.array([int(h[-2:]) % 3 == 0 for h in tv]); like = sel & (rg[v] == 3)
        err = p - y[v]
        def scores(m):
            if not m.any(): return np.full(4, np.nan)
            return 1 - np.sqrt(np.mean(err[m]**2, axis=(0,1,2), dtype=np.float64)) / REF
        r, l = scores(sel), scores(like)
        mask = np.array(OBJECTIVES[obj], dtype=bool)
        row = dict(name=d.name, mode=mode, objective=obj, seed=s, fold=f, bs=a['bs'], threads=a['threads'],
                   n_eval=int(sel.sum()), n_like=int(like.sum()),
                   score_mask=float(r[mask].mean()), like_mask=float(l[mask].mean()),
                   **{f'score_{v}':float(r[j]) for j,v in enumerate(VARS)},
                   **{f'like_{v}':float(l[j]) for j,v in enumerate(VARS)})
        rows.append(row); cache[(mode,obj,s,f)] = (r,l,row)
    if not rows:
        print('No completed DATA06 runs'); return
    pairs = []
    for (mode,obj,s,f),(r,l,row) in cache.items():
        if obj == 'all' or (mode,'all',s,f) not in cache: continue
        rr,ll,base = cache[(mode,'all',s,f)]
        if (row['bs'],row['threads']) != (base['bs'],base['threads']):
            raise ValueError('Unmatched control configuration')
        mask = np.array(OBJECTIVES[obj], dtype=bool)
        pairs.append({**row, 'baseline':base['name'],
                      'delta_mask':float((r-rr)[mask].mean()), 'delta_like':float((l-ll)[mask].mean()),
                      **{f'delta_{v}':float(r[j]-rr[j]) for j,v in enumerate(VARS) if mask[j]}})
    pd.DataFrame(rows).to_csv(RUNS/'data06_termo_individual.csv',index=False)
    if pairs:
        z=pd.DataFrame(pairs); z.to_csv(RUNS/'data06_termo_paired.csv',index=False)
        print(z.groupby(['mode','objective'])[['delta_mask','delta_like']].agg(['mean','count']).round(6).to_string())
    print('Completas DATA06 termo:',len(rows),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folds',nargs='+',type=int,choices=[2,1,0],default=[2,1]); p.add_argument('--seeds',nargs='+',type=int,choices=[0,1],default=[0])
    p.add_argument('--bs',type=int,default=8); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--min-ram',type=float,default=6); p.add_argument('--hours',type=float,default=24)
    p.add_argument('--dry-run',action='store_true'); p.add_argument('--resumen',action='store_true'); a=p.parse_args()
    if a.resumen: return summary()
    tasks=[(m,o,s,f,*config(m,o,s,f,a.bs,a.threads)) for m in MODES for o in OBJECTIVES for s in a.seeds for f in a.folds]
    print('DATA06 termo tareas:',len(tasks),flush=True)
    if a.dry_run:
        for *_,n,c in tasks: print(n,subprocess.list2cmdline(c))
        return
    import torch,psutil
    if not torch.cuda.is_available(): raise RuntimeError('CUDA no disponible')
    if not subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip().startswith('ml/'):
        raise RuntimeError('Usar worktree de modelado ml/')
    for file in ['data/train.npz','data/static.npz','train/runs/r14_pre_plan.json',*[f'train/runs/maestro_f{f}.npy' for f in a.folds]]:
        if not (ROOT/file).is_file(): raise FileNotFoundError(file)
    deadline=time.monotonic()+a.hours*3600
    for i,(m,o,s,f,n,c) in enumerate(tasks,1):
        if complete(n):
            checked_args(n,m,o,s,f,a.bs,a.threads); print('OMITIDO',n,flush=True); continue
        if time.monotonic()>=deadline: break
        while psutil.virtual_memory().available<a.min_ram*1024**3:
            if time.monotonic()>=deadline: return summary()
            print('RAM baja, esperando',flush=True); time.sleep(20)
        d=RUNS/n; d.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy(); env.update({k:str(a.threads) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')})
        print(f'[{i}/{len(tasks)}] INICIO {n}',flush=True); t0=time.monotonic()
        with (d/'console.log').open('a',encoding='utf-8') as log:
            log.write('\n'+repr(c)+'\n'); log.flush(); r=subprocess.run(c,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if r.returncode or not complete(n): raise RuntimeError(f'{n} ERROR {r.returncode}; revisar {d/"console.log"}')
        checked_args(n,m,o,s,f,a.bs,a.threads)
        print(f'FIN {n} OK {(time.monotonic()-t0)/60:.2f} min',flush=True)
    print('Pendientes:',sum(not complete(n) for *_,n,c in tasks),flush=True); summary()

if __name__=='__main__': main()
