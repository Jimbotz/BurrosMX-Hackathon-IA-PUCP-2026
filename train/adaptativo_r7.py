"""Compare R4/R5 against new families; conservative blending and frozen champion."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import adaptativo_r4 as r

def discover(t):
    names=[]
    for p in sorted(r.RUNS.glob('*_f0/DONE')):
        n=p.parent.name[:-3]
        if not n.startswith(('n_','r2_','r3_','r4_','r5_','r6_','r7_')):continue
        if not all((r.RUNS/f'{n}_f{f}'/'DONE').exists() for f in (0,1,2)):continue
        for f in (0,1,2):r.load_fold(n,f,t)
        names.append(n)
    return names

def align(spec,names):
    out=np.zeros((8,3,4,len(names))); w=np.array(spec['weights']);b=np.array(spec['bias'])
    for i,n in enumerate(spec['names']):out[...,names.index(n.removeprefix('full_'))]=w[...,i]
    return out,b

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=8);p.add_argument('--submission',type=Path);a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        if a.submission:return r.export(a.submission)
        tr=np.load(r.ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];z=r.zones(np.load(r.ROOT/'data/static.npz')['dem']);names=discover(t);assert any(n.startswith('r7_') for n in names),'No R7 completos';print('Modelos completos:',len(names),flush=True)
        prev=json.loads((r.RUNS/'r6_final_plan.json').read_text())['candidates']['selected']; pw,pb=align(prev,names)
        old=[names.index(n.removeprefix('full_')) for n in prev['names']];new=[i for i,n in enumerate(names) if n.startswith('r7_')];cpu=[i for i in new if names[i].startswith('r7_eof_')];novel=[i for i in new if names[i].startswith(('r7_axial','r7_filter','r7_haar','r7_state','r7_varmoe','r7_opmoe'))];ref=[i for i in new if i not in cpu and i not in novel]
        groups={'R6_pool':old,'R6_plus_novel':old+novel,'R6_plus_ref':old+ref,'R6_plus_cpu':old+cpu,'R6_plus_R7':old+new,'R7_only':new}
        G={}
        for f in (2,1,0):G[f]=r.gram(names,f,t,Y,z);print('Gram',f,'OK',flush=True)
        pool=r.pooled(G[1],G[2]);reports=[];rows=[];final={}
        # Candidate choice solely F1, all final fits use F2+F1. F0 is diagnostic.
        for group,ids in groups.items():
            if not ids:continue
            prior=np.ones(len(ids))/len(ids);opts=[]
            for mode,lam in [('global',1.),('hour',3.),('hour_height',1.),('hour_height',3.),('hour_height',6.)]:
                w,b=r.fit(G[2],ids,mode,.2,lam,0.,prior);s,_=r.eval_gram(G[1],ids,w,b);q=dict(group=group,mode=mode,local_lam=lam,selection_f1=s,members=len(ids));opts.append(q);rows.append(q)
            q=max(opts,key=lambda x:x['selection_f1']);w,b=r.fit(pool,ids,q['mode'],.2,q['local_lam'],0.,prior);s,rr=r.exact(names,ids,w,b,0,t,Y,z);reports.append(dict(candidate=group,**q,fold0=s,**dict(zip(r.VARS,rr))));final[group]=r.spec(names,ids,w,b);print(reports[-1],flush=True)
        # Frozen champion is a diagnostic, not an independently selected F1 score.
        def report_fixed(label,w,b):
            ids=np.flatnonzero(np.any(w>0,axis=(0,1,2))).tolist();s,rr=r.exact(names,ids,w[...,ids],b,0,t,Y,z);reports.append(dict(candidate=label,fold0=s,**dict(zip(r.VARS,rr))));return r.spec(names,ids,w[...,ids],b)
        report_fixed('R6_frozen',pw,pb)
        eligible=[q for q in reports if q['candidate'] in groups];chosen=max(eligible,key=lambda q:q['selection_f1'])['candidate'];w,b=align(final[chosen],names)
        conservative=report_fixed('R6_R7_half',.5*pw+.5*w,.5*pb+.5*b)
        plan=dict(protocol='F2 fit F1 select F2+F1 refit F0 exploratory; 50/50 fixed beforehand',elevation_edges=[1000,3000],hour_groups='UTC hour // 3',chosen_group=chosen,candidates={'selected':final[chosen],'conservative':conservative})
        (r.RUNS/'r7_final_plan.json').write_text(json.dumps(plan,indent=2));pd.DataFrame(rows).to_csv(r.RUNS/'r7_final_candidates.csv',index=False);pd.DataFrame(reports).to_csv(r.RUNS/'r7_final_report.csv',index=False);print(pd.DataFrame(reports).to_string(index=False),flush=True)
if __name__=='__main__':main()
