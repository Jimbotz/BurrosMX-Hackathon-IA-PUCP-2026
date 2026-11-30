"""Resume teachers -> 258 CV -> selection -> required full -> verified CSV."""
import argparse,subprocess,sys,time,json
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--hours-cv',type=float,default=48);p.add_argument('--hours-full',type=float,default=24);p.add_argument('--cpu-threads',type=int,default=24);p.add_argument('--gpu-threads',type=int,default=4);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--min-ram',type=float,default=6);p.add_argument('--skip-cv',action='store_true');p.add_argument('--skip-teachers',action='store_true');a=p.parse_args()
    timing=ROOT/'train/runs/r16_timing.json';timing.parent.mkdir(parents=True,exist_ok=True)
    history=json.loads(timing.read_text()) if timing.exists() else []
    def mark(stage,state):
        event=dict(stage=stage,state=state,local_time=datetime.now().astimezone().isoformat(timespec='seconds'));history.append(event);timing.write_text(json.dumps(history,indent=2));print(event,flush=True)
    def run(*x):
        stage=' '.join(map(str,x[:3]));mark(stage,'start')
        try:subprocess.run([sys.executable,'-u',*map(str,x)],cwd=ROOT,check=True)
        except BaseException:mark(stage,'interrupted_or_failed');raise
        mark(stage,'finished')
    mark('R16','start')
    from ronda16 import NEW,queue
    R=queue.RUNS;opts=['--cpu-threads',a.cpu_threads,'--gpu-threads',a.gpu_threads,'--max-batch',a.max_batch,'--min-ram',a.min_ram]
    if not a.skip_cv:
        start=time.monotonic()
        if not a.skip_teachers:run('train/maestros_r16.py','--hours',a.hours_cv,'--gpu-threads',a.gpu_threads,'--max-batch',a.max_batch)
        assert all((R/f'r16_oof_{k}_f{f}.npy').is_file() for k in ('moe','operator','warp','dilated') for f in (2,1,0,'full')) and all((R/f'r16_matched_f{f}.npy').is_file() for f in (2,1,0,'full')),'Maestros OOF incompletos'
        run('train/ronda16.py','--hours',max(0,a.hours_cv-(time.monotonic()-start)/3600),*opts)
    missing=[f'{n}_f{f}' for n in NEW for f in (2,1,0) if not queue.complete(f'{n}_f{f}',False)]
    if missing:raise SystemExit(f'CV incompleta ({len(missing)}); reanudar antes de seleccionar: {missing[:10]}')
    run('train/adaptativo_r16.py','--threads',a.cpu_threads)
    plan=R/'r16_meta_plan.json'
    if not plan.exists():print('Sin promocion. Conservar R15/R13/R6.');mark('R16','finished_no_candidate');return
    run('train/ronda16.py','--mode','full','--plan',plan,'--hours',a.hours_full,*opts)
    import adaptativo_r14 as ad
    ns=json.loads(plan.read_text())['candidates']['selected']['members'];missing=[n for n in ns if not (ad.path(n)/'test_pred.npy').is_file() or not (ad.path(n)/'DONE').is_file()]
    if missing:raise SystemExit(f'Full incompleto: {missing}; reanudar --skip-cv')
    csv=R/'submission_r16_meta_plan_selected.csv';csv.unlink(missing_ok=True);run('train/adaptativo_r14.py','--submission',plan,'--threads',a.cpu_threads);assert csv.is_file(),'CSV no generado'
    import numpy as np,pandas as pd
    s=pd.read_csv(csv);ref=pd.read_csv(ROOT/'data/sample_submission.csv');assert s.shape==(646800,5) and list(s.columns)==list(ref.columns) and s.id.equals(ref.id) and s.id.is_unique and np.isfinite(s[ad.VARS].to_numpy()).all() and s.RH.between(0,100).all();print('R16 termino, CSV valido. Nada enviado a Kaggle.');mark('R16','finished')
if __name__=='__main__':main()
