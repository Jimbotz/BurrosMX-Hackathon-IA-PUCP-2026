import argparse,subprocess,sys,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs'
def main():
    p=argparse.ArgumentParser();p.add_argument('--hours-cv',type=float,default=48);p.add_argument('--hours-full',type=float,default=24);p.add_argument('--cpu-threads',type=int,default=0);p.add_argument('--gpu-threads',type=int,default=4);p.add_argument('--cpu-workers',type=int,default=2);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--skip-cv',action='store_true');a=p.parse_args();RUNS.mkdir(parents=True,exist_ok=True)
    common=['--cpu-threads',a.cpu_threads,'--gpu-threads',a.gpu_threads,'--cpu-workers',a.cpu_workers,'--max-batch',a.max_batch]
    def run(*args):
        print('>>>',*args,flush=True);subprocess.run([sys.executable,'-u',*map(str,args)],cwd=ROOT,check=True)
    assert (RUNS/'r6_final_plan.json').is_file(),'Falta plan R6'
    if not a.skip_cv:run('train/ronda7.py','--hours',a.hours_cv,*common)
    from ronda7 import NEW,complete
    done=sum(complete(f'{n}_f{f}',False) for n in NEW for f in (0,1,2));print('CV completas',done,'/',3*len(NEW),flush=True)
    if not any(all(complete(f'{n}_f{f}',False) for f in (0,1,2)) for n in NEW):raise RuntimeError('No hay R7 con 3 folds completos')
    run('train/resumen_noche.py');run('train/adaptativo_r7.py','--threads',a.cpu_threads or max(1,(os.cpu_count() or 8)-2));run('train/ronda7.py','--mode','full','--plan','train/runs/r7_final_plan.json','--hours',a.hours_full,*common)
    plan=json.loads((RUNS/'r7_final_plan.json').read_text());missing=[n for n in {n for q in plan['candidates'].values() for n in q['names']} if not complete(n,True)]
    if missing:raise RuntimeError('Faltan full, reanudar con parametros iguales: '+str(missing))
    run('train/adaptativo_r7.py','--submission','train/runs/r7_final_plan.json')
    import pandas as pd,numpy as np
    sample=pd.read_csv(ROOT/'data/sample_submission.csv')
    for label in plan['candidates']:
        df=pd.read_csv(RUNS/f'submission_r7_final_plan_{label}.csv');assert df.shape==(646800,5) and list(df.columns)==list(sample.columns) and df.id.equals(sample.id) and df.id.is_unique and np.isfinite(df[['RH','T','U','V']]).all().all() and df.RH.between(0,100).all();print('CSV validado:',label,flush=True)
    print('R7 finalizada. No se sube automaticamente.',flush=True)
if __name__=='__main__':main()
