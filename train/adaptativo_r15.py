"""R15 meta-validation: fit early F2 -> late F2, fit entire F2 -> F1.
F0 only after selection, no Kaggle submission automatically. Existing R14 artifacts untouched.
"""
import argparse,json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import adaptativo_r14 as a
from ronda15 import META

MASK={'all':np.ones(4),'wind':np.array([0,0,1,1]),'thermo':np.array([1,1,0,0])}

def gram(names,f,t,Y,reg,z,which='all'):
    _,v,_,_=a.masks(t,f);tt=t[v];yy=Y[v];rr=reg[v];hh=a.hour(tt);pp=[a.pred(n,f,t) for n in names];K=len(names)
    keep=np.ones(len(tt),bool)
    if which=='early':keep=tt<'2024052300'
    if which=='gap':keep=(tt>='2024052300')&(tt<'2024052400')
    if which=='late':keep=tt>='2024052400'
    G=np.zeros((4,8,3,4,K,K),float);M=np.zeros((4,8,3,4,K),float);N=np.zeros((4,8,3),int)
    for g in range(4):
        for h in range(8):
            ii=np.flatnonzero(keep&(rr==g)&(hh==3*h))
            for j in range(3):
                pix=np.flatnonzero(z.ravel()==j);N[g,h,j]=len(ii)*len(pix)
                if not len(pix):continue
                for k in range(0,len(ii),4):
                    ix=ii[k:k+4];target=yy[ix].reshape(len(ix),2450,4)[:,pix,:]
                    E=np.stack([(p[ix].reshape(len(ix),2450,4)[:,pix,:]-target).reshape(-1,4) for p in pp])
                    if not np.isfinite(E).all():raise ValueError('Predicciones no finitas')
                    for u in range(4):
                        A=np.ascontiguousarray(E[:,:,u],dtype=np.float64);G[g,h,j,u]+=A@A.T;M[g,h,j,u]+=A.sum(1)
    return G,M,N

def plus(A,B):return tuple(x+y for x,y in zip(A,B))
def sse(G,w,v):return np.einsum('ghzvi,ghzvij,ghzvj->ghzv',w,G,v,optimize=True)
def metric(S,N,like=False):
    if like:S,N=S[3:4],N[3:4]
    if not N.sum():return float('nan'),np.full(4,np.nan)
    rm=np.sqrt(np.maximum(S.sum((0,1,2))/N.sum(),0));return float(1-(rm/a.REF).mean()),rm

def weights(data,ids,K,mode='hour_height'):
    w,b=a.fit(data,ids,mode,np.ones(len(ids))/len(ids));assert np.all(b==0)
    out=np.zeros((*w.shape[:-1],K));out[...,ids]=w;return out

def blend(w,ii,alpha,mask):
    x=alpha*MASK[mask];out=w*(1-x[...,None]);out[...,ii]+=x[...,None]/len(ii);return out

def diversity(G,w,eligible,mask,k=8,alpha=.1):
    """Forward greedy residual complement, fit only early F2, not raw individual score.
    Candidate objective uses each variable's normalized RMSE and the baseline residual cross-products.
    """
    N=G[2].sum();A=G[0];var=MASK[mask].astype(bool)
    base=sse(A,w,w).sum((0,1,2));cross=np.einsum('ghzvi,ghzvij->vj',w,A,optimize=True);cov=A.sum((0,1,2));chosen=[]
    for _ in range(min(k,len(eligible))):
        def obj(j):
            ids=chosen+[j];n=len(ids);e=(1-alpha)**2*base+2*alpha*(1-alpha)*cross[:,ids].mean(1)+alpha**2*cov[:,ids,:][:,:,ids].mean((1,2));return (np.sqrt(np.maximum(e[var]/N,0))/a.REF[var]).mean()
        chosen.append(min((j for j in eligible if j not in chosen),key=obj))
    return chosen

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=27);p.add_argument('--existing-only',action='store_true');p.add_argument('--min-gain',type=float,default=.0002);p.add_argument('--tag',default='r15_meta');args=p.parse_args();R=a.RUNS
    if args.existing_only and args.tag=='r15_meta':args.tag='r15_existing'
    # Remove stale promotion plan if a new run does not produce a candidate. Never touch R14.
    planpath=R/f'{args.tag}_plan.json';planpath.unlink(missing_ok=True)
    pre=json.loads((R/'r14_pre_plan.json').read_text());inv=json.loads((R/'r14_pre_inventory.json').read_text())['valid'];final=json.loads((R/'r14_final_inventory.json').read_text())['valid'];old,_,_=a.loadplan(a.R6PLAN)
    base=list(dict.fromkeys(old+[n for n in inv if n.startswith(tuple(f'r{i}_' for i in range(8,14))) and n!='r8_moe_ctrl']));assert pre['chosen']['group']=='R6_plus_R8R13' and len(base)==pre['chosen']['members']
    tr=np.load(a.ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];X=tr['X'];z=np.digitize(np.load(a.ROOT/'data/static.npz')['dem'],[1000,3000]);q=pre['threshold'];reg=a.regimes(X,q)
    new=[n for n in final if n.startswith('r14_') and 'ctrl_' not in n];
    if not args.existing_only:new+=list(META)
    valid=[];excluded={}
    # Inventory only folds 2 and 1 here; do not inspect F0 predictions/metrics before lock.
    for n in base+new:
        try:
            for f in (2,1):a.pred(n,f,t)
            p0=a.path(n,0)
            if not all((p0/k).is_file() for k in ('DONE','args.json','val_times.npy','val_pred.npy')):raise ValueError('F0 pendiente; no se consulta su score')
            valid.append(n)
        except Exception as e:excluded[n]=str(e)
    if not set(base)<=set(valid):raise RuntimeError('Falta integrante base: '+str(set(base)-set(valid)))
    names=valid;idx={n:i for i,n in enumerate(names)};K=len(names);ids=list(range(len(base)));new=[n for n in new if n in idx]
    groups={}
    rules={'r14_unet':lambda n:'_unet_distill_' in n,'r14_matrix_distill':lambda n:'_matrix_distill' in n,'r14_matrix':lambda n:'_matrix_s' in n,'r14_rotation':lambda n:'_rotation_s' in n,'r14_film':lambda n:'_film_s' in n,'r14_daily':lambda n:n.startswith('r14_daily_'),'r14_projection':lambda n:n.startswith('r14_proj_'),'r14_local':lambda n:n.startswith(('r14_local_','r14_linear_')),'r14_a3':lambda n:'_a3_s' in n,'r14_other':lambda n:n in ['r14_axial_distill','r14_haar_distill','r14_state_distill','r14_varmoe_distill'],'r14_windteacher':lambda n:'_windteacher' in n,'r14_all':lambda n:True}
    for g,rule in rules.items():
        ns=[n for n in new if n.startswith('r14_') and rule(n)]
        if ns:groups[g]=([idx[n] for n in ns],['all','wind','thermo'])
    for variant in ('ssl','wind','wind_ssl','low','high','wind_unet'):
        expected=[n for n,m in META.items() if m['variant']==variant];ns=[n for n in expected if n in idx]
        # Fixed group composition: only full 8 members in all-family pools; avoid partial selection bias.
        if len(ns)==len(expected):groups['r15_'+variant]=([idx[n] for n in ns],['wind'] if META[ns[0]]['mask']=='wind' else ['all','wind','thermo'])
        for family in ('moe','operator','warp','dilated'):
            sub=[n for n in ns if META[n]['family']==family]
            if len(sub)==2:groups[f'r15_{variant}_{family}']=([idx[n] for n in sub],['wind'] if META[sub[0]]['mask']=='wind' else ['all','wind','thermo'])
    (R/f'{args.tag}_inventory.json').write_text(json.dumps({'valid':names,'excluded':excluded},indent=2))
    print('Modelos disponibles',K,'nuevos',len(new),'grupos',len(groups),flush=True)
    with threadpool_limits(limits=args.threads):
        print('Gram F2 temprano',flush=True);E=gram(names,2,t,Y,reg,z,'early');print('Gram F2 tardio',flush=True);L=gram(names,2,t,Y,reg,z,'late');print('Gram F1',flush=True);F=gram(names,1,t,Y,reg,z);A=plus(plus(E,L),gram(names,2,t,Y,reg,z,'gap'))
        if not E[2].sum() or not L[2].sum() or not F[2].sum():raise ValueError('Bloques temporales vacios')
        we=weights(E,ids,K);wa=weights(A,ids,K)
        for mask in ('all','wind'):
            pool=[idx[n] for n in new if mask=='wind' or n not in META or META[n]['mask']=='all']
            if pool:groups['diverse_'+mask]=(diversity(E,we,pool,mask),[mask])
        bs1=sse(F[0],wa,wa);bs2=sse(L[0],we,we);s1=metric(bs1,F[2])[0];s2=metric(bs2,L[2])[0];sl=metric(bs1,F[2],True)[0]
        print('Base F1',s1,'F2 tardio',s2,'F1_like',sl,flush=True)
        rows=[]
        for g,(ii,masks) in groups.items():
            # Compute each gram cross-product once for all blend strengths.
            wg=np.zeros_like(wa);wg[...,ii]=1/len(ii)
            c1=(bs1,sse(F[0],wa,wg),sse(F[0],wg,wg));c2=(bs2,sse(L[0],we,wg),sse(L[0],wg,wg))
            for mask in masks:
                for alpha in (.05,.1,.2):
                    x=alpha*MASK[mask];mix=lambda c:(1-x)**2*c[0]+2*x*(1-x)*c[1]+x*x*c[2]
                    y,rm=metric(mix(c1),F[2]);y2,_=metric(mix(c2),L[2]);yl,_=metric(mix(c1),F[2],True)
                    rows.append(dict(group=g,mask=mask,alpha=alpha,members=len(ii),f1=y,delta_f1=y-s1,f2_late=y2,delta_f2_late=y2-s2,f1_like=yl,delta_like=yl-sl,**dict(zip(a.VARS,rm))))
            print('Evaluado',g,flush=True)
        df=pd.DataFrame(rows);df=df.sort_values('f1',ascending=False) if len(df) else df;df.to_csv(R/f'{args.tag}_candidates.csv',index=False)
        eligible=df[(df.delta_f1>=args.min_gain)&(df.delta_f2_late>0)] if len(df) else df
        chosen=None if eligible.empty else eligible.iloc[0].to_dict()
        report=dict(base_f1=s1,base_f2_late=s2,base_f1_like=sl,early_hours=int(E[2].sum()/2450),late_hours=int(L[2].sum()/2450),chosen=chosen)
        if chosen:report['members']=[names[i] for i in groups[chosen['group']][0]]
        (R/f'{args.tag}_selection.json').write_text(json.dumps(report,indent=2));print('Seleccion cerrada',report,flush=True)
        if chosen is None:
            (R/f'{args.tag}_report.json').write_text(json.dumps(report,indent=2));return
        # Refit on F2+F1 after lock. Only selected group's F0 required, no alternative selection on F0.
        ii=groups[chosen['group']][0];wf=weights(plus(A,F),ids,K);wm=blend(wf,ii,chosen['alpha'],chosen['mask']);keep=sorted(set(ids+ii));ns=[names[i] for i in keep]
        del E,L,A,F;print('Gram F0 diagnostico',flush=True);D=gram(ns,0,t,Y,reg,z)
        b0,rb=metric(sse(D[0],wf[...,keep],wf[...,keep]),D[2]);f0,rm=metric(sse(D[0],wm[...,keep],wm[...,keep]),D[2]);like,_=metric(sse(D[0],wm[...,keep],wm[...,keep]),D[2],True)
        report.update(base_f0=b0,f0=f0,delta_f0=f0-b0,f0_like=like,rmse_f0=dict(zip(a.VARS,rm)))
        (R/f'{args.tag}_report.json').write_text(json.dumps(report,indent=2));b=np.zeros(wm.shape[:-1]);plan={'threshold':q,'chosen':chosen,'protocol':'F2 early fit (May 16-22), gap May 23, F2 late (May 24-31); F2 all fit -> F1 selection; F2+F1 refit -> F0 diagnostic','candidates':{'selected':a.spec(names,list(range(K)),wm,b)}};planpath.write_text(json.dumps(plan,indent=2));print('Plan',planpath,report,flush=True)
if __name__=='__main__':main()
