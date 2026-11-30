"""R14 launch queue. 48h CV / 24h full in inicio_r14; no Kaggle upload."""
import argparse,concurrent.futures as cf,json,os,subprocess,sys,time,threading
from pathlib import Path
import psutil
from ronda8 import BASE,CFG as R8
from ronda9 import CFG as R9
from ronda10 import CFG as R10
from ronda11 import CFG as R11
from ronda12 import CFG as R12
from ronda13 import CFG as R13
from ronda7 import NEW as R7
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs'
NEW={};CFG={}
def gpu(name,kind,extra=(),seed=0,teacher=False):
    opts=BASE+['--arch_r6',kind,'--seed',str(seed)]+list(extra)
    if teacher:opts+=['--distill_r10','train/runs/maestro_f{fold}.npy','--distill_alpha','.3']
    NEW['r14_'+name]=('exp_r14.py',opts,8)
# Matched controls for hardware/seed, excluded from novelty-only pool.
for k in ['moe','operator','warp','dilated']:
    for seed in [0,1]:gpu(f'{k}_addctrl_s{seed}',k,['--rank_r6','64'] if k=='operator' else [],seed)
for k in ['moe','operator','pyramid']:
    for seed in [0,1]:gpu(f'{k}_dayctrl_s{seed}',k,['--day_r6']+(['--rank_r6','64'] if k=='operator' else []),seed)
# Physical head with paired seeds, independent families. Teacher comparisons hold other options fixed.
for k in ['moe','operator','warp','dilated']:
    for seed in [0,1]:gpu(f'{k}_matrix_s{seed}',k,['--wind_r14','matrix']+(['--rank_r6','64'] if k=='operator' else []),seed)
for k in ['moe','warp']:
    for seed in [0,1]:gpu(f'{k}_rotation_s{seed}',k,['--wind_r14','rotation'],seed)
for k in ['moe','operator','pyramid']:
    for seed in [0,1]:gpu(f'{k}_film_s{seed}',k,['--day_r6','--film_r14']+(['--rank_r6','64'] if k=='operator' else []),seed)
# Distillation transfer with different fine decoders and seeds; compare existing R11 alpha .5 and R12.
for k in ['operator','dilated','pyramid','warp']:
    for seed in [0,1]:
        opts=list(R11[f'r11_{k}_distill']);opts[opts.index('--distill_alpha')+1]='.3';opts+=['--seed',str(seed)]
        NEW[f'r14_{k}_a3_s{seed}']=('exp_r14.py',opts,8)
        NEW[f'r14_{k}_unet_distill_s{seed}']=('exp_r14.py',opts+['--deep_r12','unet'],8)
for k in ['moe','warp']:
    gpu(f'{k}_matrix_distill',k,['--wind_r14','matrix','--deep_r12','unet'],0,True)
    gpu(f'{k}_windteacher',k,['--teacher_wind_only'],0,True)
for k in ['axial','haar','state','varmoe']:
    gpu(f'{k}_distill',k,[],0,True)
# Joint 24-hour trajectories, direct physical output; train with real labels or fixed teacher.
for k in ['gru','conv']:
    for seed in [0,1]:
        NEW[f'r14_daily_{k}_s{seed}']=('daily_r14.py',['--kind',k,'--seed',str(seed)],1)
    NEW[f'r14_daily_{k}_distill']=('daily_r14.py',['--kind',k,'--teacher','train/runs/maestro_f{fold}.npy'],1)
# CPU independent hypotheses: soft divergence and local flow-response regression.
for depth,lam in [(0,0),(0,1),(1200,.3),(1200,1),(1200,3),(2500,1)]:
    NEW[f'r14_proj_d{depth}_l{str(lam).replace(".","p")}']=('cpu_r14.py',['--kind','projection','--depth',str(depth),'--lam',str(lam)],0)
for kind in ['linear','local']:
    for lam in [0,1]:
        for reg in [.2,1.]:NEW[f'r14_{kind}_l{lam}_r{str(reg).replace(".","p")}']=('cpu_r14.py',['--kind',kind,'--depth','1200','--lam',str(lam),'--reg',str(reg)],0)
for rr,script in [(R8,'exp_r8.py'),(R9,'exp_r9.py'),(R10,'exp_r10.py'),(R11,'exp_r10.py'),(R12,'exp_r12.py'),(R13,'exp_r12.py')]:CFG.update({n:(script,o,8) for n,o in rr.items()})
CFG.update({n:(script,o+extra,b) for n,(script,o,b,extra) in R7.items()})
CFG.update(NEW)

def complete(n,full):
    p=RUNS/n;return all((p/x).is_file() for x in ['DONE','args.json','result.json','test_pred.npy' if full else 'val_pred.npy']+([] if full else ['val_times.npy']))

def summary():
    rows=[]
    import numpy as np
    from adaptativo_r14 import pred,regimes,wind,REF,masks,hour
    tr=np.load(ROOT/'data/train.npz');t=tr['times'].astype(str);X=tr['X'];Y=tr['Y'];m,_,_,_=masks(t,2);q=float(np.quantile(np.linalg.norm(wind(X[m & (hour(t)%3==0)]),axis=1),2/3));reg=regimes(X,q)
    for n in NEW:
        for f in [2,1,0]:
            k=f'{n}_f{f}';p=RUNS/k
            if complete(k,False):
                r=json.loads((p/'result.json').read_text());_,v,_,_=masks(t,f);P=pred(n,f,t);sel=hour(t[v])%3==0;like=sel & (reg[v]==3);err=P[sel]-Y[v][sel];rm=np.sqrt(np.mean(err**2,axis=(0,1,2),dtype=np.float64));rm_like=np.sqrt(np.mean((P[like]-Y[v][like])**2,axis=(0,1,2),dtype=np.float64)) if like.any() else np.full(4,np.nan);rows.append(dict(name=n,fold=f,score=float(1-(rm/REF).mean()),score_like=float(1-(rm_like/REF).mean()),like_hours=int(like.sum()),**dict(zip(['RH','T','U','V'],rm))))
    if rows:
        import pandas as pd
        df=pd.DataFrame(rows);df.to_csv(RUNS/'r14_individual.csv',index=False)
        pivot=df.pivot(index='name',columns='fold',values='score').reindex(columns=[0,1,2]);pivot['mean']=pivot[[0,1,2]].mean(axis=1,skipna=False);pivot.to_csv(RUNS/'r14_individual_summary.csv');print(pivot.to_string())
        paired=[]
        for n in NEW:
            ctrl=None
            for test,ref in [('_matrix_s','_addctrl_s'),('_rotation_s','_addctrl_s'),('_film_s','_dayctrl_s'),('_unet_distill_s','_a3_s')]:
                if test in n:ctrl=n.replace(test,ref);break
            if ctrl in pivot.index and n in pivot.index and pivot.loc[[n,ctrl],[0,1,2]].notna().all().all():
                dd=pivot.loc[n]-pivot.loc[ctrl];paired.append(dict(name=n,control=ctrl,delta_f0=dd[0],delta_f1=dd[1],delta_f2=dd[2],delta_mean=dd['mean'],positive_mean_and_f1=bool(dd['mean']>0 and dd[1]>0)))
        pd.DataFrame(paired).to_csv(RUNS/'r14_paired.csv',index=False)
    print('Completos:',len(rows),'de',len(NEW)*3,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['cv','full'],default='cv');p.add_argument('--hours',type=float,default=48);p.add_argument('--cpu-threads',type=int,default=27);p.add_argument('--gpu-threads',type=int,default=4);p.add_argument('--cpu-workers',type=int,default=3);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--min-ram',type=float,default=6);p.add_argument('--names',nargs='+');p.add_argument('--plan',type=Path);p.add_argument('--dry-run',action='store_true');p.add_argument('--resumen',action='store_true');p.add_argument('--include-r7',action='store_true');a=p.parse_args();full=a.mode=='full'
    if a.resumen:return summary()
    names=a.names or (list(NEW)+(list(R7) if a.include_r7 and not full else []))
    if a.plan:
        assert full
        from adaptativo_r14 import path
        wanted=sorted({n for x in json.loads(a.plan.read_text())['candidates'].values() for n in x['members']}); names=[]
        for n in wanted:
            pp=path(n)
            if (pp/'DONE').exists() and (pp/'test_pred.npy').exists():continue
            if n not in CFG:print('FULL NO REPRODUCIBLE AUTOMATICAMENTE:',n,'recuperar prediccion original',flush=True);continue
            names.append(n)
    if set(names)-CFG.keys():p.error(str(set(names)-CFG.keys()))
    logical=os.cpu_count() or 8;cpu=min(a.cpu_threads or logical-a.gpu_threads-1,max(1,logical-a.gpu_threads-1));workers=min(cpu,a.cpu_workers);threads=max(1,cpu//workers);end=time.monotonic()+a.hours*3600; lock=threading.Lock(); tasks={True:[],False:[]}
    for n in names:
        script,opts,b=CFG[n];isgpu=bool(b)
        for f in ([None] if full else [2,1,0]):
            key='full_'+n if full else f'{n}_f{f}';cfg=[x.replace('{fold}','full' if full else str(f)) for x in opts];nt=a.gpu_threads if isgpu else threads
            cmd=[sys.executable,'-u',str(ROOT/'train'/script),'--name',key,'--threads',str(nt)]+cfg+(['--full'] if full else ['--fold',str(f)])
            if isgpu:cmd+=['--device','cuda','--bs',str(min(b,a.max_batch))]+([] if script=='daily_r14.py' else ['--predict_bs',str(min(b,a.max_batch))])
            tasks[isgpu].append((key,cmd,nt))
    print(f'CPU {cpu} hilos / {workers} workers / {threads} por worker, GPU {a.gpu_threads}, total {sum(map(len,tasks.values()))}',flush=True)
    if a.dry_run:
        for q in tasks.values():
            for n,c,_ in q:print('INICIO',n,' '.join(c[2:]))
        return
    RUNS.mkdir(parents=True,exist_ok=True)
    for n in ['train.npz','static.npz']+(['test.npz'] if full else []):assert (ROOT/'data'/n).is_file(),n
    if tasks[True]:
        import torch;assert torch.cuda.is_available(),'CUDA no disponible'
    def work(task):
        n,c,nt=task
        if complete(n,full):print('OMITIDO',n,flush=True);return
        for flag in ('--distill_r10','--teacher'):
            if flag in c and not (ROOT/c[c.index(flag)+1]).exists():print('PENDIENTE MAESTRO',n,c[c.index(flag)+1],flush=True);return
        with lock:
            while psutil.virtual_memory().available<a.min_ram*1024**3:
                if time.monotonic()>=end:return
                print('RAM baja, esperando',flush=True);time.sleep(20)
            if time.monotonic()>=end:return
            d=RUNS/n;d.mkdir(exist_ok=True);env=os.environ.copy();env.update({k:str(nt) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']});log=(d/'console.log').open('a',encoding='utf8');log.write('\n'+repr(c)+'\n');log.flush();print('INICIO',n,flush=True);proc=subprocess.Popen(c,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);time.sleep(2)
        try:rc=proc.wait()
        finally:log.close()
        print('FIN',n,'OK' if rc==0 and complete(n,full) else f'ERROR {rc}',flush=True)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool,cf.ThreadPoolExecutor(max_workers=1) as gpu:
        fs=[pool.submit(work,x) for x in tasks[False]]+[gpu.submit(work,x) for x in tasks[True]]
        for f in fs:f.result()
    missing=[n for q in tasks.values() for n,_,_ in q if not complete(n,full)];print('Pendientes:',len(missing),missing,flush=True)
    if not full:summary()
if __name__=='__main__':main()
