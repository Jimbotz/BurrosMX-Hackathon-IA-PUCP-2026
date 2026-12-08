"""Parallel resource-aware CPU/GPU queues. Zero CPU threads = automatic budget."""
import argparse, concurrent.futures as cf, json, os, subprocess, sys, time, threading
from pathlib import Path
import psutil
import ronda5 as prev
from ronda2 import variant
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs';CFG=prev.r.CFG.copy();NEW={}
BASE='--base interp --bias_days 14 --lags -3 -2 -1 0 1 2 3 --feats vap daily wind --loss metric --epochs 22 --swa_from 12 --width 48 --amp --static_plus --init --hour_onehot --lr .0015'.split()
def gpu(n,kind,opts=BASE,b=8,extra=()):NEW['r6_'+n]=('exp_r6.py',opts+['--arch_r6',kind]+list(extra),b,[])
for n,k,e in [('operator32','operator',['--rank_r6','32']),('operator64','operator',['--rank_r6','64']),('day','day',['--day_r6']),('warp','warp',[]),('moe','moe',[]),('pyramid','pyramid',[]),('dilated','dilated',[])]:gpu(n,k,extra=e)
for n,k,e in [('operator_day','operator',['--rank_r6','48','--day_r6']),('day64','day',['--day_r6']),('warp_day','warp',['--day_r6']),('moe_day','moe',['--day_r6']),('pyramid_day','pyramid',['--day_r6']),('dilated_day','dilated',['--day_r6'])]:gpu(n,k,variant(BASE,width=64),extra=e)
gpu('operator_long','operator',variant(BASE,epochs=35,swa_from=20,lr=.001),extra=['--rank_r6','48'])
gpu('day_wind','day',variant(BASE,vw=[.85,.85,1.15,1.15]),extra=['--day_r6'])
gpu('warp_s9','warp',variant(BASE,seed=9,bias_days=30));gpu('moe_s9','moe',variant(BASE,seed=9,bias_days=30));gpu('pyramid_s9','pyramid',variant(BASE,seed=9,bias_days=30))
# Reproduce distinct documented colleague-style configurations using our forward protocol, not his predictions.
W=CFG['r3_wind_bias14'][1]; I=CFG['r3_wind_init'][1]; C=CFG['r3_causal'][1]
for n,opts in [('ref_official',variant(W,seed=11)),('init_s11',variant(I,seed=11)),('causal_s11',variant(C,seed=11)),('ref_smooth',variant(W,epochs=18,swa_from=10,lr=.001,seed=12)),('ref_w128',variant(W,width=128,seed=13))]:
    # exp_noche flags and official fixed denominator (remove ref_train).
    NEW['r6_'+n]=('exp_noche.py',[x for x in opts if x!='--ref_train'],8,[])
def cpu(n,kind,extra):NEW['r6_'+n]=('cpu_r6.py',['--kind',kind]+extra.split(),0,[])
for n,k,x in [('kernel_local','kernel','--components 48 --alpha .5 --bandwidth 2'),('kernel_day','kernel','--context day --components 64 --alpha .5 --bandwidth 2'),('kernel_whiten','kernel','--whiten --components 32 --alpha .5 --bandwidth 2'),('kernel_smooth','kernel','--components 64 --alpha 2 --bandwidth 4 --phase 1'),('kernel_localsharp','kernel','--components 32 --alpha .25 --bandwidth 1 --phase 2'),('kernel_day_smooth','kernel','--context day --components 48 --alpha 2 --bandwidth 4'),('analog_resid','analog','--neighbors 40 --bandwidth 1 --strength .7 --phase 1'),('analog_day','analog','--context day --neighbors 60 --bandwidth 2 --strength .7 --phase 2'),('analog_whiten','analog','--whiten --components 32 --neighbors 24 --bandwidth 1 --strength .5'),('analog_recent','analog','--neighbors 80 --bandwidth 2 --bias_days 7 --strength .5')]:cpu(n,k,x)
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
