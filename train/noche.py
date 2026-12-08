"""Cola de experimentos CPU/GPU, logs y reanudación. Ejecutar desde raíz."""
import argparse, concurrent.futures, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'train/runs'; RUNS.mkdir(parents=True,exist_ok=True)
BASE='--base interp --bias_days 30 --lags -3 -2 -1 0 1 2 3 --feats vap daily --loss metric --epochs 15 --swa_from 8 --width 64 --amp'.split()
GPU={
 'n_ref96': BASE+['--width','96','--ref_train','--xattn','--postnorm'],
 'n_metric96': BASE+['--width','96','--xattn','--postnorm'],
 'n_recent14': BASE+['--bias_days','14','--xattn','--postnorm'],
 'n_climwind': ['--base','clim','--lags','-3','-2','-1','0','1','2','3','--feats','vap','daily','wind','--static_plus','--width','64','--loss','metric','--vw','.6','.6','1.4','1.4','--epochs','15','--swa_from','8','--amp'],
 'n_convlstm': BASE+['--convlstm'],
 'n_window': BASE+['--swin'],
 'n_metric96_s1': BASE+['--width','96','--xattn','--postnorm','--seed','1'],
}
GPU={k:GPU[k] for k in ['n_metric96','n_convlstm','n_window','n_climwind','n_ref96','n_recent14','n_metric96_s1']}
CPU={'n_ridge': ['--kind','ridge','--components','48','--alpha','30'], 'n_boost':['--kind','boost','--components','32'], 'n_ridge_closer':['--kind','ridge','--components','24','--alpha','100','--bias_days','14']}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--hours',type=float,default=10); p.add_argument('--mode',choices=['cv','full'],default='cv'); p.add_argument('--names',nargs='+'); p.add_argument('--folds',type=int,nargs='+',default=[2,1,0]); p.add_argument('--cpu-threads',type=int,default=8); p.add_argument('--gpu-threads',type=int,default=3); p.add_argument('--batch',type=int,default=8); p.add_argument('--samples',type=int,default=700000); p.add_argument('--trees',type=int,default=650); p.add_argument('--cpu-only',action='store_true'); p.add_argument('--gpu-only',action='store_true'); p.add_argument('--dry-run',action='store_true'); a=p.parse_args(); assert not(a.cpu_only and a.gpu_only)
    if a.mode=='full' and not a.names: p.error('full requiere --names (selecciona después de validar)')
    if a.names and set(a.names)-set(GPU)-set(CPU): p.error('nombres desconocidos: '+str(set(a.names)-set(GPU)-set(CPU)))
    if not a.dry_run:
        for f in ['train.npz','test.npz','static.npz','sample_submission.csv']:
            if not (ROOT/'data'/f).is_file(): p.error(f'Falta data/{f}')
    end=time.monotonic()+a.hours*3600
    def worker(which, configs):
        threads=a.cpu_threads if which=='cpu' else a.gpu_threads
        env=os.environ.copy(); env.update({k:str(threads) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']}); env['PYTHONUNBUFFERED']='1'
        for n,opts in configs.items():
            if a.names and n not in a.names: continue
            for f in (a.folds if a.mode=='cv' else [None]):
                name=f'{n}_f{f}' if f is not None else f'full_{n}'; out=RUNS/name; out.mkdir(exist_ok=True)
                if (out/'DONE').exists(): print('OMITIDO',name,flush=True); continue
                if not a.dry_run and time.monotonic()>=end: print('Presupuesto agotado; no se inicia',name,flush=True); return
                script='cpu_noche.py' if which=='cpu' else 'exp_noche.py'
                cmd=[sys.executable,'-u',str(ROOT/'train'/script),'--name',name,'--threads',str(threads)]+opts+(['--fold',str(f)] if f is not None else ['--full'])
                if which=='cpu': cmd+=['--samples',str(a.samples),'--trees',str(a.trees)]
                else: cmd+=['--device','cuda','--bs',str(a.batch),'--predict_bs',str(a.batch)]
                print('INICIO',name,' '.join(cmd[2:]),flush=True)
                if a.dry_run: continue
                try:
                    import psutil
                    while psutil.virtual_memory().available<3*1024**3:
                        if time.monotonic()>=end: return
                        print('Menos de 3 GiB RAM disponible, esperando 30 s',flush=True); time.sleep(30)
                except ImportError: pass
                with (out/'console.log').open('a',encoding='utf8') as log:
                    log.write('\n'+str(cmd)+'\n'); log.flush(); rc=subprocess.call(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                print('FIN',name,'OK' if rc==0 else f'ERROR {rc}, revisar console.log',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[]
        if not a.gpu_only: jobs.append(pool.submit(worker,'cpu',CPU))
        if not a.cpu_only:
            import torch
            if a.dry_run or torch.cuda.is_available(): jobs.append(pool.submit(worker,'gpu',GPU))
            else: print('CUDA no disponible: se omite GPU. Instala PyTorch CUDA y revisa nvidia-smi.',flush=True)
        for j in jobs:j.result()
    print('Colas terminadas. Para comparar: python train/resumen_noche.py',flush=True)
if __name__=='__main__': main()
