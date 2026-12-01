"""Run CV and local selection; deliberately no full fit or Kaggle export."""
import argparse,subprocess,sys,json
from datetime import datetime
from ronda17 import NEW,queue

def main():
    p=argparse.ArgumentParser();p.add_argument('--hours-cv',type=float,default=24);p.add_argument('--cpu-threads',type=int,default=24);p.add_argument('--gpu-threads',type=int,default=4);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--min-ram',type=float,default=6);p.add_argument('--skip-cv',action='store_true');a=p.parse_args()
    R=queue.RUNS;R.mkdir(parents=True,exist_ok=True);timing=R/'r17_timing.json';events=json.loads(timing.read_text()) if timing.exists() else []
    def mark(stage,state):
        event=dict(stage=stage,state=state,local_time=datetime.now().astimezone().isoformat(timespec='seconds'));events.append(event);timing.write_text(json.dumps(events,indent=2));print(event,flush=True)
    def run(stage,*args):
        mark(stage,'start')
        try:subprocess.run([sys.executable,'-u',*map(str,args)],cwd=queue.ROOT,check=True)
        except BaseException:mark(stage,'interrupted_or_failed');raise
        mark(stage,'finished')
    assert (R/'r16_meta_report.json').is_file(),'R16 report missing'
    mark('R17','start')
    if not a.skip_cv:run('CV','train/ronda17.py','--hours',a.hours_cv,'--cpu-threads',a.cpu_threads,'--gpu-threads',a.gpu_threads,'--max-batch',a.max_batch,'--min-ram',a.min_ram)
    missing=[f'{n}_f{f}' for n in NEW for f in (2,1,0) if not queue.complete(f'{n}_f{f}',False)]
    if missing:mark('R17','incomplete');raise SystemExit(f'CV incompleta: {len(missing)}; reanudar. {missing[:10]}')
    run('selection','train/adaptativo_r17.py','--threads',a.cpu_threads)
    print('R17 terminado: revisar reportes; no se hizo full ni submission.',flush=True);mark('R17','finished')
if __name__=='__main__':main()
