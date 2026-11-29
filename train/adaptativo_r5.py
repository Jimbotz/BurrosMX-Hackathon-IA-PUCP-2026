"""Ablacion controlada R4/R5, seleccion F1, F0 solo descriptivo. No usa test para seleccionar."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import adaptativo_r4 as r

def discover(t):
    names=[]
    for p in sorted(r.RUNS.glob('*_f0/DONE')):
        n=p.parent.name[:-3]
        if not n.startswith(('n_','r2_','r3_','r4_','r5_')):continue
        if not all((r.RUNS/f'{n}_f{f}'/'DONE').exists() for f in (0,1,2)):continue
        for f in (0,1,2):r.load_fold(n,f,t)
        names.append(n)
    return names

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=4);p.add_argument('--submission',type=Path);a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        if a.submission:return r.export(a.submission)
        tr=np.load(r.ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];z=r.zones(np.load(r.ROOT/'data/static.npz')['dem']);names=discover(t); assert any(n.startswith('r5_') for n in names),'Faltan R5 completos';print('Modelos completos',len(names),flush=True)
        G={}
        for f in (2,1,0):G[f]=r.gram(names,f,t,Y,z);print('Gram',f,'OK',flush=True)
        allids=list(range(len(names))); old=[i for i,n in enumerate(names) if not n.startswith('r5_')]; r3=[i for i in old if not names[i].startswith('r4_')]; dyn=[i for i,n in enumerate(names) if n.startswith('r5_dyn')]; hours=[i for i,n in enumerate(names) if n.startswith(('r5_ref','r5_conv'))];
        groups={'R3_pool':r3,'R4_pool':old,'R4_plus_dyn':old+dyn,'R4_plus_hours':old+hours,'all':allids}
        groups={k:sorted(set(ids)) for k,ids in groups.items() if ids}
        diag=np.diagonal(G[2][0].sum((0,1)),axis1=-2,axis2=-1); rank=1-(np.sqrt(diag/G[2][2].sum())/r.REF[:,None]).mean(0)
        # compact candidate: rank in F2 only, with at least one best model per family.
        fam={}
        for i,n in enumerate(names):fam.setdefault(r.family(n),[]).append(i)
        compact=set(max(ids,key=lambda i:rank[i]) for ids in fam.values());compact.update(np.argsort(rank)[-12:].tolist());groups['compact']=sorted(compact)
        candidates=[];reports=[];final={};pool=r.pooled(G[1],G[2]);
        for group,ids in groups.items():
            ns=[names[i] for i in ids];prior=r.prior_for(ns,'equal');opts=[]
            for mode,lam in [('global',1.),('hour',1.),('hour',3.),('hour_height',1.),('hour_height',3.),('hour_height',6.)]:
                w,b=r.fit(G[2],ids,mode,.2,lam,0.,prior);s,_=r.eval_gram(G[1],ids,w,b);row=dict(group=group,mode=mode,local_lam=lam,selection_f1=s,members=len(ids));opts.append(row);candidates.append(row)
            best=max(opts,key=lambda x:x['selection_f1']);w,b=r.fit(pool,ids,best['mode'],.2,best['local_lam'],0.,prior);s,rr=r.exact(names,ids,w,b,0,t,Y,z);reports.append(dict(candidate=group,**best,fold0=s,**dict(zip(r.VARS,rr))));final[group]=r.spec(names,ids,w,b);print(reports[-1],flush=True)
        # R4 frozen comparison; F1 not reported because weights saw F1.
        prev=json.loads((r.RUNS/'r4_final_plan.json').read_text())['candidates']['adaptive'];ids=[names.index(n.removeprefix('full_')) for n in prev['names']];s,rr=r.exact(names,ids,np.array(prev['weights']),np.array(prev['bias']),0,t,Y,z);reports.append(dict(candidate='R4_frozen',fold0=s,**dict(zip(r.VARS,rr))))
        chosen=max([q for q in reports if q['candidate'] not in ('R4_frozen','compact')],key=lambda q:q['selection_f1'])['candidate'];print('Seleccion F1:',chosen,flush=True)
        # Export chosen and compact, even if frozen R4 is better on exploratory F0. User decides submission.
        plan=dict(protocol='F2 fit F1 select; F2+F1 refit; F0 exploratory',elevation_edges=[1000,3000],hour_groups='UTC hour // 3',chosen_group=chosen,candidates={'selected':final[chosen],'compact':final['compact']})
        (r.RUNS/'r5_final_plan.json').write_text(json.dumps(plan,indent=2));pd.DataFrame(candidates).to_csv(r.RUNS/'r5_final_candidates.csv',index=False);pd.DataFrame(reports).to_csv(r.RUNS/'r5_final_report.csv',index=False);print(pd.DataFrame(reports).to_string(index=False),flush=True)
if __name__=='__main__':main()
