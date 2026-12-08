"""Automatizador Python: código de retorno real + archivos DONE. Sin Start-Process."""
import argparse,subprocess,sys,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs'
def main():
    p=argparse.ArgumentParser();p.add_argument('--hours-cv',type=float,default=6);p.add_argument('--hours-full',type=float,default=3);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--cpu-threads',type=int,default=6);p.add_argument('--gpu-threads',type=int,default=3);p.add_argument('--skip-corrector',action='store_true');p.add_argument('--skip-cv',action='store_true');a=p.parse_args();RUNS.mkdir(parents=True,exist_ok=True)
    def run(*args):
        print('>>>',*args,flush=True);subprocess.run([sys.executable,'-u',*map(str,args)],cwd=ROOT,check=True)
    if not (RUNS/'r4_final_plan.json').exists():raise FileNotFoundError('Falta r4_final_plan.json')
    cpu=None; log=None
    try:
        if not a.skip_corrector:
            if (RUNS/'corrector_r5/DONE').exists() and (RUNS/'submission_r5_corrector.csv').exists():print('Corrector R5 omitido: ya completo',flush=True)
            else:
                log=(RUNS/'r5_corrector.log').open('w',encoding='utf8');env=os.environ.copy();env.update({k:str(a.cpu_threads) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']});cpu=subprocess.Popen([sys.executable,'-u','train/corrector_r5.py','--threads',str(a.cpu_threads)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
        if not a.skip_cv:run('train/ronda5.py','--gpu-only','--hours',a.hours_cv,'--max-batch',a.max_batch,'--gpu-threads',a.gpu_threads)
    finally:
        if cpu is not None:
            rc=cpu.wait();log.close();ok=rc==0 and (RUNS/'corrector_r5/DONE').exists() and (RUNS/'submission_r5_corrector.csv').exists();print('Corrector R5:', 'OK' if ok else f'ERROR {rc}; revisar r5_corrector.log',flush=True)
    from ronda5 import NEW
    missing=[f'{n}_f{f}' for n in NEW for f in (0,1,2) if not (RUNS/f'{n}_f{f}'/'DONE').exists() or not (RUNS/f'{n}_f{f}'/'val_pred.npy').exists()]
    print('R5 CV completas:',len(NEW)*3-len(missing),'/',len(NEW)*3,flush=True)
    if missing:print('CV pendientes; se seleccionara solo con modelos de tres folds completos:',missing,flush=True)
    run('train/resumen_noche.py');run('train/adaptativo_r5.py');run('train/ronda5.py','--mode','full','--plan','train/runs/r5_final_plan.json','--hours',a.hours_full,'--max-batch',a.max_batch,'--gpu-threads',a.gpu_threads,'--cpu-threads',a.cpu_threads)
    spec=json.loads((RUNS/'r5_final_plan.json').read_text());members={n for c in spec['candidates'].values() for n in c['names']};missing=[n for n in sorted(members) if not (RUNS/n/'DONE').exists() or not (RUNS/n/'test_pred.npy').exists()]
    if missing:raise RuntimeError('Reentrenamientos pendientes; reanudar con mismos parametros: '+str(missing))
    run('train/adaptativo_r5.py','--submission','train/runs/r5_final_plan.json')
    import numpy as np,pandas as pd
    template=pd.read_csv(ROOT/'data/sample_submission.csv')
    for label in spec['candidates']:
        df=pd.read_csv(RUNS/f'submission_r5_final_plan_{label}.csv');assert df.shape==(646800,5) and list(df.columns)==list(template.columns) and df.id.equals(template.id) and df.id.is_unique and np.isfinite(df[['RH','T','U','V']].to_numpy()).all() and df.RH.between(0,100).all();print('CSV validado:',label,flush=True)
    print('R5 terminada; comprobar reportes y CSV. Ninguna submission se sube automaticamente.',flush=True)
if __name__=='__main__':main()
