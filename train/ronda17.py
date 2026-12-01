"""32 configs / 96 CV; R17 robustness, reuse R15 controls."""
import ronda16 as prior
from ronda15 import NEW as R15
queue=prior.queue
NEW={}; META={}
for family in ('moe','warp','operator'):
    for seed in (0,1):
        for source,variants in [('wind_unet',('group','recent','speed','group_speed'))]+([('wind',('group','speed'))] if family!='operator' else []):
            control=f'r15_{family}_{source}_s{seed}'
            for variant in variants:
                opts=list(R15[control][1]); flags=[]
                if variant in ('group','group_speed'):flags+=['--robust_r17','group']
                if variant=='recent':flags+=['--robust_r17','recent']
                if variant in ('speed','group_speed'):flags+=['--speed_r17','.2']
                name=f'r17_robust_{family}_{source}_{variant}_s{seed}'
                NEW[name]=('exp_r17.py',opts+flags,8)
                META[name]=dict(family=family,seed=seed,variant=source+'_'+variant,mask='wind',control=control)


def summary():
    # Same masked metrics, threshold, timestamps and comparisons as R16.
    import numpy as np,pandas as pd,json
    import adaptativo_r14 as a
    R=queue.RUNS;tr=np.load(queue.ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];X=tr['X'];q=json.loads((R/'r14_pre_plan.json').read_text())['threshold'];reg=a.regimes(X,q)
    rows=[];pairs=[];cache={}
    def calc(n,f):
        if (n,f) in cache:return cache[n,f]
        _,v,_,_=a.masks(t,f);s=a.hour(t[v])%3==0;l=s&(reg[v]==3);p=a.pred(n,f,t);err=p-Y[v]
        rm=np.sqrt(np.mean(err[s]**2,axis=(0,1,2),dtype=np.float64));rl=np.sqrt(np.mean(err[l]**2,axis=(0,1,2),dtype=np.float64)) if l.any() else np.full(4,np.nan)
        cache[n,f]=rm,rl;return rm,rl
    for n,m in META.items():
        for f in (2,1,0):
            if not queue.complete(f'{n}_f{f}',False):continue
            rm,rl=calc(n,f);sc=lambda r:float(1-(r[2:]/a.REF[2:]).mean());res=json.loads((R/f'{n}_f{f}'/'result.json').read_text());rows.append(dict(name=n,fold=f,**m,score_mask=sc(rm),like_mask=sc(rl),score=float(1-(rm/a.REF).mean()),minutes=res['minutes'],**dict(zip(a.VARS,rm))))
            c=m['control']
            if queue.complete(f'{c}_f{f}',False):
                cr,cl=calc(c,f);delta=(cr-rm)/a.REF;dl=(cl-rl)/a.REF;pairs.append(dict(name=n,fold=f,**m,delta_mask=sc(rm)-sc(cr),delta_like=sc(rl)-sc(cl),delta_U=float(delta[2]),delta_V=float(delta[3]),delta_U_like=float(dl[2]),delta_V_like=float(dl[3])))
    if rows:
        d=pd.DataFrame(rows);d.to_csv(R/'r17_individual.csv',index=False);print(d.groupby('variant')[['score_mask','like_mask']].agg(['mean','count']).to_string())
    if pairs:
        d=pd.DataFrame(pairs);d.to_csv(R/'r17_paired.csv',index=False);print(d.groupby('variant')[['delta_mask','delta_like','delta_U','delta_V']].mean().to_string())
    print('Completos R17',len(rows),'de',len(NEW)*3,flush=True)

if __name__=='__main__':
    queue.CFG.update(R15);queue.CFG.update(prior.NEW);queue.CFG.update(NEW);queue.NEW=NEW;queue.summary=summary;queue.main()
