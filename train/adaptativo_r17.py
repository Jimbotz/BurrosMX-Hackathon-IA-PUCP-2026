"""R17 robustness: compare against locked R16 recipe.
Fit early F2 -> late F2; full F2 -> F1; refit only selected recipe for F0.
All specialist masks enforced, no test opened until export by adaptativo_r14.
"""
import argparse,json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import adaptativo_r14 as a
import adaptativo_r15 as m
from ronda15 import META as M15
from ronda16 import MASK,VARS,FAMILIES
from ronda17 import META

def blend(w,ids,alpha,mask):
    x=alpha*np.asarray(MASK[mask],float);o=w*(1-x[...,None]);o[...,ids]+=x[...,None]/len(ids);return o

def recipe_weights(data,base,locked,K):
    return blend(m.weights(data,base,K),locked,.2,'all')

def mixes(weights,groups):
    o=weights
    for ii,alpha,mask in groups:o=blend(o,ii,alpha,mask)
    return o

def exact(data,w):return m.metric(m.sse(data[0],w,w),data[2])

def group_products(F,L,wf,wl,ids):
    wg=np.zeros_like(wf);wg[...,ids]=1/len(ids)
    return m.sse(F[0],wf,wg),m.sse(L[0],wl,wg),m.sse(F[0],wg,wg),m.sse(L[0],wg,wg)

def evaluate_pair(F,L,baseline,products,mask,alpha):
    s1,s2,sl,bs1,bs2=baseline;c1,c2,g1,g2=products;x=alpha*np.array(MASK[mask]);y1=(1-x)**2*bs1+2*x*(1-x)*c1+x*x*g1;y2=(1-x)**2*bs2+2*x*(1-x)*c2+x*x*g2
    return row(y1,y2,F,L,s1,s2,sl)

def row(y1,y2,F,L,s1,s2,sl):
    f1,rm=m.metric(y1,F[2]);late,_=m.metric(y2,L[2]);like,_=m.metric(y1,F[2],True);return dict(f1=f1,f2_late=late,f1_like=like,delta_f1=f1-s1,delta_f2_late=late-s2,delta_like=like-sl,**dict(zip(VARS,rm)))

def masks_for(mask):
    if mask=='all':return ['all','wind','thermo',*VARS]
    if mask=='wind':return ['wind','U','V']
    return [mask]

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=24);p.add_argument('--existing-only',action='store_true');p.add_argument('--min-gain',type=float,default=.0002);p.add_argument('--like-tol',type=float,default=.0003);args=p.parse_args();R=a.RUNS;tag='r17_meta';planpath=R/f'{tag}_plan.json';planpath.unlink(missing_ok=True)
    pre=json.loads((R/'r14_pre_plan.json').read_text());rep=json.loads((R/'r15_meta_report.json').read_text());prev=json.loads((R/'r16_meta_report.json').read_text());inv=json.loads((R/'r14_pre_inventory.json').read_text())['valid'];old,_,_=a.loadplan(a.R6PLAN)
    base=list(dict.fromkeys(old+[n for n in inv if n.startswith(tuple(f'r{i}_' for i in range(8,14))) and n!='r8_moe_ctrl']));assert pre['chosen']['group']=='R6_plus_R8R13' and len(base)==pre['chosen']['members']
    locked=rep['members'];assert set(locked)=={'r15_warp_ssl_s0','r15_warp_ssl_s1'} and rep['chosen']['alpha']==.2 and rep['chosen']['mask']=='all','R15 recipe differs; stop rather than silently use wrong baseline'
    tr=np.load(a.ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];X=tr['X'];z=np.digitize(np.load(a.ROOT/'data/static.npz')['dem'],[1000,3000]);q=pre['threshold'];reg=a.regimes(X,q)
    oldrecipe=prev['recipe']; added=list(dict.fromkeys(n for piece in oldrecipe for n in piece['members']))
    meta=META
    if args.existing_only:raise ValueError('R17 requires new CV')
    valid=[];excluded={}
    for n in dict.fromkeys(base+locked+added+list(meta)):
        try:
            for f in (2,1):a.pred(n,f,t)
            if not all((a.path(n,0)/x).is_file() for x in ('DONE','args.json','val_times.npy','val_pred.npy')):raise ValueError('F0 artifact missing')
            valid.append(n)
        except Exception as e:excluded[n]=str(e)
    assert set(base+locked+added)<=set(valid),str(excluded);names=valid;ix={n:i for i,n in enumerate(names)};K=len(names);bi=[ix[n] for n in base];li=[ix[n] for n in locked]; ri=[([ix[n] for n in piece['members']],piece['alpha'],piece['mask']) for piece in oldrecipe]
    assert set(meta)<=set(valid),f'Missing R17 CV: {excluded}'
    groups={};rules={}
    for n,v in meta.items():
        prefix=n.split('_')[0];key=(prefix,v['variant'],v['mask']);rules.setdefault((*key,v['family']),[]).append(n);rules.setdefault((*key,'allfamilies'),[]).append(n)
    for (prefix,variant,mask,fam),ns in rules.items():
        if all(n in ix for n in ns):groups[f'{prefix}_{variant}_{mask}_{fam}']=([ix[n] for n in ns],masks_for(mask))
    (R/f'{tag}_inventory.json').write_text(json.dumps(dict(valid=names,excluded=excluded),indent=2));print('Modelos',K,'grupos completos',len(groups),flush=True)
    with threadpool_limits(limits=args.threads):
        print('Gram F2 temprano',flush=True);E=m.gram(names,2,t,Y,reg,z,'early');print('Gram F2 tardio',flush=True);L=m.gram(names,2,t,Y,reg,z,'late');A=m.plus(m.plus(E,L),m.gram(names,2,t,Y,reg,z,'gap'));print('Gram F1',flush=True);F=m.gram(names,1,t,Y,reg,z)
        we=mixes(recipe_weights(E,bi,li,K),ri);wa=mixes(recipe_weights(A,bi,li,K),ri);bs1=m.sse(F[0],wa,wa);bs2=m.sse(L[0],we,we);s1=m.metric(bs1,F[2])[0];s2=m.metric(bs2,L[2])[0];sl=m.metric(bs1,F[2],True)[0];baseline=(s1,s2,sl,bs1,bs2);print('Base R16 F1 / F2 tardio / like',s1,s2,sl,flush=True)
        if abs(s1-prev['chosen']['f1'])>1e-6 or abs(s2-prev['chosen']['f2_late'])>1e-6 or abs(sl-prev['chosen']['f1_like'])>1e-6:raise RuntimeError('R16 baseline parity failed')
        rows=[];recipes={}
        for g,(ids,ms) in groups.items():
            products=group_products(F,L,wa,we,ids)
            for mask in ms:
                for alpha in (.05,.1,.2,.35):
                    key=f'{g}:{mask}:{alpha}';recipes[key]=[(ids,alpha,mask)];rows.append(dict(candidate=key,group=g,mask=mask,alpha=alpha,members=len(ids),**evaluate_pair(F,L,baseline,products,mask,alpha)))
            print('Evaluado',g,flush=True)
        df=pd.DataFrame(rows)
        if not df.empty:
            # One additional deterministic joint recipe: disjoint single-variable modifications.
            ok=df[(df.delta_f1>0)&(df.delta_f2_late>0)&(df.delta_like>=-args.like_tol)]
            pieces=[]
            for v in VARS:
                sub=ok[ok['mask']==v].sort_values('f1',ascending=False)
                if len(sub):pieces+=recipes[sub.iloc[0].candidate]
            if len(pieces)>=2:
                y1=m.sse(F[0],mixes(wa,pieces),mixes(wa,pieces));y2=m.sse(L[0],mixes(we,pieces),mixes(we,pieces));key='joint_disjoint';recipes[key]=pieces;rows.append(dict(candidate=key,group=key,mask='joint',alpha=0,members=len(set(i for ids,_,_ in pieces for i in ids)),**row(y1,y2,F,L,s1,s2,sl)))
        df=pd.DataFrame(rows).sort_values('f1',ascending=False);df.to_csv(R/f'{tag}_candidates.csv',index=False)
        eligible=df[(df.delta_f1>=args.min_gain)&(df.delta_f2_late>0)&(df.delta_like>=-args.like_tol)];chosen=None if eligible.empty else eligible.iloc[0].to_dict();report=dict(base_f1=s1,base_f2_late=s2,base_f1_like=sl,chosen=chosen,min_gain=args.min_gain,like_tol=args.like_tol);recipe=[]
        if chosen:
            recipe=recipes[chosen['candidate']];report['recipe']=[dict(members=[names[i] for i in ids],alpha=alpha,mask=mask) for ids,alpha,mask in recipe]
        (R/f'{tag}_selection.json').write_text(json.dumps(report,indent=2));print('Seleccion cerrada',report,flush=True)
        if not chosen:(R/f'{tag}_report.json').write_text(json.dumps(report,indent=2));return
        wf=mixes(recipe_weights(m.plus(A,F),bi,li,K),ri);wm=mixes(wf,recipe);keep=sorted(set(bi+li+[i for ids,_,_ in ri+recipe for i in ids]));ns=[names[i] for i in keep];del E,L,A,F
        print('Gram F0 diagnostico',flush=True);D=m.gram(ns,0,t,Y,reg,z);b0,rb=exact(D,wf[...,keep]);f0,rm=exact(D,wm[...,keep]);like=m.metric(m.sse(D[0],wm[...,keep],wm[...,keep]),D[2],True)[0];base_like=m.metric(m.sse(D[0],wf[...,keep],wf[...,keep]),D[2],True)[0];assert abs(b0-prev['f0'])<1e-6,'R16 F0 parity failed'
        report.update(base_f0=b0,f0=f0,delta_f0=f0-b0,base_f0_like=base_like,f0_like=like,rmse_f0=dict(zip(VARS,rm)));(R/f'{tag}_report.json').write_text(json.dumps(report,indent=2));plan={'threshold':q,'chosen':chosen,'recipe':oldrecipe+report['recipe'],'candidates':{'selected':a.spec(names,list(range(K)),wm,np.zeros(wm.shape[:-1]))}};planpath.write_text(json.dumps(plan,indent=2));print('Plan',planpath,report,flush=True)
if __name__=='__main__':main()
