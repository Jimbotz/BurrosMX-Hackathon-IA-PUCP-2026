"""Ronda 3: cola reproducible CPU/GPU, no cambia corridas anteriores."""
import argparse, concurrent.futures, json, os, subprocess, sys, time
from pathlib import Path
import psutil
from ronda2 import GPU2, variant
from noche import GPU, CPU
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'train/runs'
BASE='--base interp --bias_days 30 --lags -3 -2 -1 0 1 2 3 --feats vap daily --loss metric --epochs 15 --swa_from 8 --width 96 --amp'.split()
REF=BASE+['--ref_train','--xattn','--postnorm']
WIND=GPU2['r2_refwind']; INIT=GPU2['r2_refinit']; CONV=GPU2['r2_conv14']; CX=GPU2['r2_convx']
# name -> script, options, batch (0 means CPU), optional sample/tree overrides
CFG={}
def neural(n,opts,b=16,dew=False): CFG['r3_'+n]=('exp_r3_dew.py' if dew else 'exp_noche.py',opts,b,[])
def cpu(n,opts,samples=700000,trees=650,phys=False): CFG['r3_'+n]=('cpu_r3_physics.py' if phys else 'cpu_noche.py',opts,0,['--samples',str(samples),'--trees',str(trees)])
# First test high-value diversity and colleague's original hypotheses under forward CV.
neural('wind_init',WIND+['--init','--hour_onehot'])
neural('causal',BASE+['--tattn','causal'],16)
neural('causal_x',BASE+['--tattn','causal','--xattn','--postnorm'],16)
neural('causal_wind',variant(BASE,feats=['vap','daily','wind'])+['--static_plus','--tattn','causal','--xattn','--postnorm'],16)
neural('wind_s3',variant(WIND,seed=3),8)
neural('init_s3',variant(INIT,seed=3),8)
neural('convx_s3',variant(CX,seed=3),8)
neural('conv14_s4',variant(CONV,seed=4),8)
neural('wind_b32',WIND,32)
neural('init_b32',INIT,32)
neural('wide128',variant(BASE,width=128),16)
neural('wide128_ref',variant(REF,width=128),16)
neural('suave',variant(BASE,epochs=25,swa_from=12,lr=.001),32)
neural('wind_bias7',variant(WIND,bias_days=7),16)
neural('wind_bias14',variant(WIND,bias_days=14),16)
neural('wind_weights',variant(WIND,vw=[.75,.8,1.15,1.3]),16)
neural('wind_wd',variant(WIND,wd=.003),16)
neural('init_weights',variant(INIT,vw=[.9,1.15,1,1]),16)
neural('conv_init',CONV+['--init','--hour_onehot','--static_plus'],16)
neural('convx_wind',variant(CX,feats=['vap','daily','wind'])+['--static_plus'],16)
neural('wind_past',variant(WIND,lags=[-6,-5,-4,-3,-2,-1,0]),16)
neural('dew_base',BASE+['--xattn','--postnorm'],8,True)
neural('dew_wind',variant(BASE,feats=['vap','daily','wind'])+['--static_plus','--xattn','--postnorm'],8,True)
neural('dew_init',BASE+['--xattn','--postnorm','--init','--hour_onehot'],8,True)
neural('dew_conv',variant(BASE,width=64,bias_days=14)+['--convlstm'],8,True)
# CPU: new physics features and alternative regularization, no huge simultaneous matrices.
B=['--kind','boost','--components','32']
cpu('phys14',B+['--bias_days','14'],phys=True)
cpu('phys30',B+['--bias_days','30'],phys=True)
cpu('phys_smooth',B+['--bias_days','14','--leaves','31','--min_leaf','300','--eta','.025'],900000,900,True)
cpu('phys_deep',B+['--bias_days','30','--leaves','95','--min_leaf','200'],900000,800,True)
cpu('boost_more',B+['--bias_days','14','--seed','29'],1000000,900)
cpu('ridge_strong',['--kind','ridge','--components','16','--alpha','300','--bias_days','14'])
# Existing configurations for a full run if a missing member is needed.
for n,opts in {**GPU,**GPU2}.items(): CFG[n]=('exp_noche.py',opts,8,[])
from ronda2 import CPU2
for n,opts in {**CPU,**CPU2}.items(): CFG[n]=('cpu_noche.py',opts,0,['--samples','700000','--trees','650'])
NEW=[n for n in CFG if n.startswith('r3_')]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--hours',type=float,default=8);p.add_argument('--mode',choices=['cv','full'],default='cv');p.add_argument('--names',nargs='+');p.add_argument('--plan',type=Path);p.add_argument('--folds',nargs='+',type=int,default=[2,1,0]);p.add_argument('--cpu-threads',type=int,default=8);p.add_argument('--gpu-threads',type=int,default=3);p.add_argument('--max-batch',type=int,default=32);p.add_argument('--dry-run',action='store_true');p.add_argument('--cpu-only',action='store_true');p.add_argument('--gpu-only',action='store_true');a=p.parse_args()
    if a.hours<=0 or a.max_batch<1 or a.cpu_only and a.gpu_only: p.error('argumentos invalidos')
    if a.plan:
        if a.mode!='full' or a.names: p.error('--plan requiere --mode full sin --names')
        spec=json.loads(a.plan.read_text()); a.names=sorted({n.removeprefix('full_') for c in spec['candidates'].values() for n,w in zip(c['names'],c['weights_model_max']) if w>0})
    if a.mode=='full' and not a.names:p.error('full requiere --names o --plan')
    names=a.names or NEW
    if set(names)-set(CFG):p.error('nombres desconocidos: '+str(set(names)-set(CFG)))
    if not a.dry_run:
        for n in ['train.npz','test.npz','static.npz','sample_submission.csv']:
            if not (ROOT/'data'/n).exists():p.error('falta data/'+n)
    RUNS.mkdir(parents=True,exist_ok=True); end=time.monotonic()+a.hours*3600
    def work(gpu):
        for n in names:
            script,opts,b,extra=CFG[n]
            if bool(b)!=gpu: continue
            for f in a.folds if a.mode=='cv' else [None]:
                name=n+f'_f{f}' if f is not None else 'full_'+n; out=RUNS/name; done=out/'DONE'; pred=out/('val_pred.npy' if f is not None else 'test_pred.npy')
                if done.exists() and pred.exists(): print('OMITIDO',name,flush=True);continue
                threads=a.gpu_threads if gpu else a.cpu_threads; bs=min(b,a.max_batch) if gpu else 0
                cmd=[sys.executable,'-u',str(ROOT/'train'/script),'--name',name,'--threads',str(threads)]+opts+(['--fold',str(f)] if f is not None else ['--full'])+(['--device','cuda','--bs',str(bs),'--predict_bs',str(bs)] if gpu else extra)
                print('INICIO',name,' '.join(cmd[2:]),flush=True)
                if a.dry_run:continue
                while psutil.virtual_memory().available<4*1024**3:
                    if time.monotonic()>=end:return
                    print('RAM disponible <4 GiB; espera 30s',flush=True);time.sleep(30)
                if time.monotonic()>=end:return
                out.mkdir(exist_ok=True); env=os.environ.copy(); env.update({k:str(threads) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']})
                with (out/'console.log').open('a',encoding='utf8') as log:
                    log.write('\n'+repr(cmd)+'\n');log.flush();rc=subprocess.call(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                print('FIN',name,'OK' if rc==0 and done.exists() and pred.exists() else f'ERROR {rc}: revisar console.log',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[]
        if not a.gpu_only:jobs.append(pool.submit(work,False))
        if not a.cpu_only:
            if a.dry_run:jobs.append(pool.submit(work,True))
            else:
                import torch
                if torch.cuda.is_available():jobs.append(pool.submit(work,True))
                else:print('CUDA no disponible; GPU omitida',flush=True)
        for j in jobs:j.result()
    print('Colas terminadas. Revisar errores y DONE; no implica que todas las corridas hayan terminado.',flush=True)
if __name__=='__main__':main()
