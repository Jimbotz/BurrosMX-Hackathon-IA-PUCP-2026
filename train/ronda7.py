"""R7 resource-aware queues, reusing previous model definitions."""
import argparse, concurrent.futures as cf, json, os, subprocess, sys, time, threading
from pathlib import Path
import psutil
import ronda6 as prev
from ronda2 import variant
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs';CFG=prev.CFG.copy();NEW={}
BASE=prev.BASE.copy()
def gpu(n,kind,opts=BASE,b=8,extra=()):NEW['r7_'+n]=('exp_r7.py',opts+['--arch_r6',kind]+list(extra),b,[])
for n in ('axial','filter','haar','varmoe','opmoe'):
    gpu(n,n);gpu(n+'64',n,variant(BASE,width=64),extra=['--rank_r6','64'] if n=='opmoe' else [])
# Chronological sequence for state-space variants; no appended initial slot.
statebase=[v for v in BASE if v!='--init']
gpu('state','state',statebase);gpu('state_long','state',variant(statebase,lags=list(range(-12,1)),width=64))
# Complement promising architectures; change one or two meaningful factors.
gpu('moe64','moe',variant(BASE,width=64));gpu('moe_wind','moe',variant(BASE,vw=[.85,.85,1.15,1.15]));gpu('warp64','warp',variant(BASE,width=64));gpu('warp_wind','warp',variant(BASE,vw=[.85,.85,1.15,1.15]));gpu('operator96','operator',variant(BASE,width=64),extra=['--rank_r6','96']);gpu('operator_wind','operator',variant(BASE,vw=[.85,.85,1.15,1.15]),extra=['--rank_r6','64'])
def cpu(n,kind,extra):NEW['r7_'+n]=('cpu_r7.py',['--kind',kind]+extra.split(),0,[])
for n,k,opts in [('eof_pls32','pls','--rank 32 --components 48'),('eof_pls64','pls','--rank 64 --components 64 --context day'),('eof_tree32','trees','--rank 32 --trees 350 --leaf 8'),('eof_tree64','trees','--rank 64 --trees 500 --leaf 12 --context day'),('eof_rff48','rff','--rank 48 --rff 768 --alpha 3'),('eof_rff96','rff','--rank 96 --rff 1024 --alpha 8 --context day')]:cpu(n,k,opts)
cpu('eof_hist24','hist','--rank 24 --trees 180 --leaf 15');cpu('eof_hist40','hist','--rank 40 --trees 240 --leaf 20 --context day')
CFG.update(NEW)
def complete(name,full):
    p=RUNS/name;return (p/'DONE').is_file() and (p/('test_pred.npy' if full else 'val_pred.npy')).is_file()
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['cv','full'],default='cv');p.add_argument('--hours',type=float,default=24);p.add_argument('--cpu-threads',type=int,default=0);p.add_argument('--gpu-threads',type=int,default=4);p.add_argument('--cpu-workers',type=int,default=2);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--plan',type=Path);p.add_argument('--names',nargs='+');p.add_argument('--dry-run',action='store_true');a=p.parse_args();full=a.mode=='full';logical=os.cpu_count() or 8;budget=a.cpu_threads or max(1,logical-a.gpu_threads-2);workers=min(a.cpu_workers,budget);assert a.hours>0 and a.max_batch>0 and workers>0 and a.gpu_threads>0
    names=a.names or list(NEW)
    if a.plan:
        assert full; names=sorted({n.removeprefix('full_') for x in json.loads(a.plan.read_text())['candidates'].values() for n in x['names']})
    if set(names)-CFG.keys():p.error('unknown '+str(set(names)-CFG.keys()))
    if not a.dry_run:
        for n in ('train.npz','test.npz','static.npz','sample_submission.csv'):assert (ROOT/'data'/n).is_file(),n
        import torch
        assert torch.cuda.is_available(),'CUDA no disponible'
    RUNS.mkdir(parents=True,exist_ok=True); end=time.monotonic()+3600*a.hours; lock=threading.Lock(); tasks={False:[],True:[]}
    for n in names:
        script,opts,b,extra=CFG[n]; gpu=bool(b)
        for f in ([None] if full else [2,1,0]):
            name='full_'+n if full else f'{n}_f{f}'
            threads=a.gpu_threads if gpu else max(1,budget//workers)
            cmd=[sys.executable,'-u',str(ROOT/'train'/script),'--name',name,'--threads',str(threads)]+opts+(['--full'] if full else ['--fold',str(f)])+(['--device','cuda','--bs',str(min(a.max_batch,b)),'--predict_bs',str(min(a.max_batch,b))] if gpu else extra)
            tasks[gpu].append((name,cmd,threads))
    print(f'CPU logicos={logical}; presupuesto CPU={budget}; workers={workers}; hilos por worker={max(1,budget//workers)}; GPU threads={a.gpu_threads}; tareas={sum(map(len,tasks.values()))}',flush=True)
    def work(task):
        name,cmd,threads=task
        if complete(name,full):print('OMITIDO',name,flush=True);return
        if a.dry_run:print('INICIO',name,' '.join(cmd[2:]),flush=True);return
        # Serialize launch and stagger workers to let allocations settle. Not a hard RAM cap.
        with lock:
            while psutil.virtual_memory().available<6*1024**3:
                if time.monotonic()>=end:return
                print('RAM baja; espera 20s',flush=True);time.sleep(20)
            if time.monotonic()>=end:return
            out=RUNS/name;out.mkdir(exist_ok=True);env=os.environ.copy();env.update({k:str(threads) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']})
            log=(out/'console.log').open('a',encoding='utf8');log.write('\n'+repr(cmd)+'\n');log.flush();print('INICIO',name,flush=True)
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);time.sleep(3)
        try:rc=proc.wait()
        finally:log.close()
        print('FIN',name,'OK' if rc==0 and complete(name,full) else f'ERROR {rc}: revisar console.log',flush=True)
    with cf.ThreadPoolExecutor(max_workers=workers) as c, cf.ThreadPoolExecutor(max_workers=1) as g:
        futures=[c.submit(work,t) for t in tasks[False]]+[g.submit(work,t) for t in tasks[True]]
        for f in futures:f.result()
    if a.dry_run:return
    missing=[n for q in tasks.values() for n,_,_ in q if not complete(n,full)]
    print('Pendientes:',len(missing),missing,flush=True)
if __name__=='__main__':main()
