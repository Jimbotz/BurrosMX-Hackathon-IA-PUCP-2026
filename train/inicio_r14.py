"""Orchestrate pre-integration, new CV, post-integration, selected full and export."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--hours-cv',type=float,default=48);p.add_argument('--hours-full',type=float,default=24);p.add_argument('--cpu-threads',type=int,default=27);p.add_argument('--gpu-threads',type=int,default=4);p.add_argument('--cpu-workers',type=int,default=3);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--min-ram',type=float,default=6);p.add_argument('--skip-pre',action='store_true');p.add_argument('--skip-cv',action='store_true');p.add_argument('--include-r7',action='store_true');a=p.parse_args()
    def run(*x):subprocess.run([sys.executable,'-u',*map(str,x)],cwd=ROOT,check=True)
    opts=['--cpu-threads',a.cpu_threads,'--gpu-threads',a.gpu_threads,'--cpu-workers',a.cpu_workers,'--max-batch',a.max_batch,'--min-ram',a.min_ram]
    if not a.skip_pre:
        run('train/adaptativo_r14.py','--threads',a.cpu_threads,'--tag','r14_pre');run('train/adaptativo_r14.py','--submission','train/runs/r14_pre_plan.json','--threads',a.cpu_threads)
    if not a.skip_cv:run('train/ronda14.py','--hours',a.hours_cv,*opts,*(['--include-r7'] if a.include_r7 else []))
    run('train/adaptativo_r14.py','--threads',a.cpu_threads,'--tag','r14_final')
    run('train/ronda14.py','--mode','full','--plan','train/runs/r14_final_plan.json','--hours',a.hours_full,*opts)
    run('train/adaptativo_r14.py','--submission','train/runs/r14_final_plan.json','--threads',a.cpu_threads)
    print('R14 finalizada (verificar pendientes y CSV). Nada se envio a Kaggle.',flush=True)
if __name__=='__main__':main()
