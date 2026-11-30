"""48 configurations, paired against existing R14/R12/R13 artifacts. Reuse queue."""
import json,sys
import ronda14 as queue
from ronda8 import BASE
from pathlib import Path
NEW={};META={}
for kind in ('moe','operator','warp','dilated'):
    for seed in (0,1):
        base=BASE+['--arch_r6',kind,'--seed',str(seed)]+(['--rank_r6','64'] if kind=='operator' else [])
        ctrl=f'r14_{kind}_addctrl_s{seed}'
        # Use identical existing distilled U-Net recipe, including rank, schedule and seed.
        if kind=='moe':
            dist=base+['--deep_r12','unet','--distill_r10','train/runs/maestro_f{fold}.npy','--distill_alpha','.3']
            dctrl='r12_moe_unet_distill' if seed==0 else 'r13_moe_unet_distill_s1'
        else:
            dctrl=f'r14_{kind}_unet_distill_s{seed}';dist=list(queue.CFG[dctrl][1])
        for variant,opts,control,mask in [
            ('ssl',base+['--ssl_epochs','8'],ctrl,'all'),
            ('wind',base+['--vw','0','0','1','1'],ctrl,'wind'),
            ('wind_ssl',base+['--vw','0','0','1','1','--ssl_epochs','8'],f'r15_{kind}_wind_s{seed}','wind'),
            ('low',dist+['--distill_band','low'],dctrl,'all'),
            ('high',dist+['--distill_band','high'],dctrl,'all'),
            ('wind_unet',dist+['--vw','0','0','1','1'],dctrl,'wind')]:
            n=f'r15_{kind}_{variant}_s{seed}';NEW[n]=('exp_r15.py',opts,8);META[n]=dict(family=kind,variant=variant,control=control,mask=mask,seed=seed)

def summary():
    import numpy as np,pandas as pd
    from adaptativo_r14 import pred,masks,hour,REF,wind,regimes
    R=queue.RUNS;tr=np.load(queue.ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];X=tr['X'];m,_,_,_=masks(t,2);q=float(np.quantile(np.linalg.norm(wind(X[m&(hour(t)%3==0)]),axis=1),2/3));rg=regimes(X,q)
    rows=[];paired=[]
    def calc(n,f):
        _,v,_,_=masks(t,f);p=pred(n,f,t);s=hour(t[v])%3==0;like=s&(rg[v]==3)
        rm=np.sqrt(np.mean((p[s]-Y[v][s])**2,axis=(0,1,2),dtype=np.float64)); rl=np.sqrt(np.mean((p[like]-Y[v][like])**2,axis=(0,1,2),dtype=np.float64)) if like.any() else np.full(4,np.nan)
        return float(1-(rm/REF).mean()),float(1-(rm[2:]/REF[2:]).mean()),float(1-(rl/REF).mean()),float(1-(rl[2:]/REF[2:]).mean()),rm
    for n,meta in META.items():
        for f in (2,1,0):
            if not queue.complete(f'{n}_f{f}',False):continue
            s,w,l,lw,rm=calc(n,f);rows.append(dict(name=n,fold=f,**meta,score=s,wind_score=w,score_like=l,wind_like=lw,**dict(zip(['RH','T','U','V'],rm))))
            c=meta['control']
            if queue.complete(f'{c}_f{f}',False):
                cs,cw,cl,clw,_=calc(c,f);paired.append(dict(name=n,control=c,fold=f,delta_score=s-cs,delta_wind=w-cw,delta_like=l-cl,delta_wind_like=lw-clw,**{k:meta[k] for k in ('family','variant','mask','seed')}))
    if rows:
        pd.DataFrame(rows).to_csv(R/'r15_individual.csv',index=False)
        print(pd.DataFrame(rows).groupby(['variant','mask'])[['score','wind_score','wind_like']].mean().to_string())
    if paired:pd.DataFrame(paired).to_csv(R/'r15_paired.csv',index=False)
    print('Completos R15',len(rows),'de',len(NEW)*3,flush=True)

if __name__=='__main__':
    queue.NEW=NEW;queue.CFG.update(NEW);queue.summary=summary;queue.main()
