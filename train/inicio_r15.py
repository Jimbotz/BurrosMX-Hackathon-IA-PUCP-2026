"""Run R15 CV, blocked meta selection, then full only selected required members. No Kaggle upload."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--hours-cv',type=float,default=48);p.add_argument('--hours-full',type=float,default=24);p.add_argument('--cpu-threads',type=int,default=27);p.add_argument('--gpu-threads',type=int,default=4);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--min-ram',type=float,default=6);p.add_argument('--skip-cv',action='store_true');a=p.parse_args()
    def run(*x):subprocess.run([sys.executable,'-u',*map(str,x)],cwd=ROOT,check=True)
    opts=['--cpu-threads',a.cpu_threads,'--gpu-threads',a.gpu_threads,'--max-batch',a.max_batch,'--min-ram',a.min_ram]
    if not a.skip_cv:run('train/ronda15.py','--hours',a.hours_cv,*opts)
    run('train/adaptativo_r15.py','--threads',a.cpu_threads)
    plan=ROOT/'train/runs/r15_meta_plan.json'
    if not plan.exists():print('No se promovio candidato. Mantener R14_pre/R13/R6.');return
    run('train/ronda15.py','--mode','full','--plan',plan,'--hours',a.hours_full,*opts)
    run('train/adaptativo_r14.py','--submission',plan,'--threads',a.cpu_threads)
    print('R15 termino. Revisar diagnostico F0, pendientes y formato del CSV. Nada se envio a Kaggle.')
if __name__=='__main__':main()
