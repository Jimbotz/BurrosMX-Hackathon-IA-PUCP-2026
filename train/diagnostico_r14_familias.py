"""R14 follow-up: marginal family blends; no new training or Kaggle upload.
Place in train/ and run from repository root. F2 fit, F1 select, F0 diagnostic.
"""
import argparse, json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import adaptativo_r14 as a

MASKS = {'all': [1,1,1,1], 'wind': [0,0,1,1], 'thermo': [1,1,0,0]}
ALPHAS = (.05,.10,.20)

def sse(G, w, v):
    return np.einsum('ghzvi,ghzvij,ghzvj->ghzv',w,G,v,optimize=True)

def score(S,N,like=False):
    if like: S,N=S[3:4],N[3:4]
    if not N.sum(): return float('nan')
    return float(1-(np.sqrt(np.maximum(S.sum((0,1,2))/N.sum(),0))/a.REF).mean())

def components(G,wb,wg):
    return sse(G,wb,wb),sse(G,wb,wg),sse(G,wg,wg)

def mixed(c,alpha,mask):
    x=alpha*np.asarray(MASKS[mask]); b,d,g=c
    return (1-x)**2*b+2*x*(1-x)*d+x*x*g

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=27);p.add_argument('--min-gain',type=float,default=.0002);args=p.parse_args()
    R=a.RUNS
    pre=json.loads((R/'r14_pre_plan.json').read_text()); inv=json.loads((R/'r14_pre_inventory.json').read_text())['valid']; final=json.loads((R/'r14_final_inventory.json').read_text())['valid']
    assert pre['chosen']['group']=='R6_plus_R8R13', 'El plan pre no coincide con el de esta auditoria.'
    old,_,_=a.loadplan(a.R6PLAN)
    base=list(dict.fromkeys(old+[n for n in inv if n.startswith(tuple(f'r{i}_' for i in range(8,14))) and n!='r8_moe_ctrl']))
    assert len(base)==pre['chosen']['members'], (len(base),pre['chosen']['members'])
    new=[n for n in final if n.startswith('r14_') and 'ctrl_' not in n]
    assert len(new)==62, f'Se esperaban 62 modelos R14, encontrados {len(new)}'
    names=base+new; idx={n:i for i,n in enumerate(names)}; K=len(names); ids=list(range(len(base)))
    for n in names:
        path=a.path(n); assert (path/'DONE').exists() and (path/'test_pred.npy').exists(), f'Falta full: {n}'
    groups={
        'unet_distill':lambda n:'_unet_distill_' in n,
        'matrix_distill':lambda n:'_matrix_distill' in n,
        'matrix_plain':lambda n:'_matrix_s' in n,
        'rotation':lambda n:'_rotation_s' in n,
        'film':lambda n:'_film_s' in n,
        'daily':lambda n:n.startswith('r14_daily_'),
        'projection':lambda n:n.startswith('r14_proj_'),
        'local_linear':lambda n:n.startswith(('r14_local_','r14_linear_')),
        'distill_a3':lambda n:'_a3_s' in n,
        'other_distill':lambda n:n in ['r14_axial_distill','r14_haar_distill','r14_state_distill','r14_varmoe_distill'],
        'windteacher':lambda n:'_windteacher' in n,
        'all_r14':lambda n:True}
    groups={g:[idx[n] for n in new if rule(n)] for g,rule in groups.items()}; groups={g:i for g,i in groups.items() if i}
    tr=np.load(a.ROOT/'data/train.npz');t=tr['times'].astype(str);X=tr['X'];Y=tr['Y'];z=np.digitize(np.load(a.ROOT/'data/static.npz')['dem'],[1000,3000]);q=pre['threshold'];reg=a.regimes(X,q)
    with threadpool_limits(limits=args.threads):
        G={}
        for f in (2,1):
            print('Gram fold',f,flush=True); G[f]=a.gram(names,f,t,Y,reg,z)
        row=pre['chosen']; ff=[a.family(n) for n in base]; prior=np.ones(len(base))/len(base) if row['prior']=='member' else np.array([1/(len(set(ff))*ff.count(x)) for x in ff])
        w,b=a.fit(G[2],ids,row['mode'],prior);assert np.all(b==0)
        wb=np.zeros((*w.shape[:-1],K));wb[...,ids]=w
        baseline={f:score(sse(G[f][0],wb,wb),G[f][2]) for f in (2,1)}
        assert abs(baseline[1]-row['selection_f1'])<1e-7,(baseline,row)
        print('Baseline F1',baseline[1],flush=True)
        rows=[]
        for g,ii in groups.items():
            wg=np.zeros_like(wb);wg[...,ii]=1/len(ii)
            cc={f:components(G[f][0],wb,wg) for f in (2,1)}
            for mask in MASKS:
                for alpha in ALPHAS:
                    s1=score(mixed(cc[1],alpha,mask),G[1][2]);s2=score(mixed(cc[2],alpha,mask),G[2][2]);like=score(mixed(cc[1],alpha,mask),G[1][2],True)
                    rows.append(dict(group=g,members=len(ii),mask=mask,alpha=alpha,f1=s1,delta_f1=s1-baseline[1],f2_fit=s2,delta_f2=s2-baseline[2],f1_like=like))
            print('Grupo',g,'evaluado',flush=True)
        df=pd.DataFrame(rows).sort_values('f1',ascending=False);df.to_csv(R/'r14_marginal_candidates.csv',index=False)
        eligible=df[(df.delta_f1>=args.min_gain)&(df.delta_f2>0)]; chosen=None if eligible.empty else eligible.iloc[0].to_dict()
        (R/'r14_marginal_selection.json').write_text(json.dumps({'base_f1':baseline[1],'chosen':chosen},indent=2))
        print(df.groupby('group',sort=False).head(1).to_string(index=False),flush=True)
        # The selection is locked. F0 is not used to choose candidates.
        pooled=tuple(x+y for x,y in zip(G[2],G[1]));w,b=a.fit(pooled,ids,row['mode'],prior);del pooled,G
        wb[...,ids]=w;print('Gram fold 0 (diagnostic)',flush=True);G0=a.gram(names,0,t,Y,reg,z)
        f0=score(sse(G0[0],wb,wb),G0[2]);print('Baseline F0',f0,flush=True)
        report={'base_f0':f0,'base_f1':baseline[1],'chosen':chosen}
        if chosen is not None:
            ii=groups[chosen['group']];wg=np.zeros_like(wb);wg[...,ii]=1/len(ii);x=chosen['alpha']*np.asarray(MASKS[chosen['mask']]);wm=wb*(1-x[...,None])+wg*x[...,None]
            s0=score(sse(G0[0],wm,wm),G0[2]);report.update(f0=s0,delta_f0=s0-f0)
            plan={'threshold':q,'protocol':'F2 fit, F1 exploratory selection, F2+F1 refit, F0 diagnostic','chosen':chosen,'candidates':{'selected':a.spec(names,list(range(K)),wm,b)}}
            (R/'r14_marginal_plan.json').write_text(json.dumps(plan,indent=2))
        (R/'r14_marginal_report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
        print('Fin. No se genero ni envio un CSV de Kaggle.',flush=True)
if __name__=='__main__':main()
