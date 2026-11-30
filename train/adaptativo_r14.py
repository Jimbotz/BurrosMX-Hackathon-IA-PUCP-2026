"""R14: integration without overwriting repro runs. F2 fit -> F1 select -> F0 report.
Group weights (regime, UTC hour//3, height, variable, member). No test until export.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs';sys.path.insert(0,str(ROOT))
from cpu_noche import masks,REF
from modelo import hour
R6PLAN=ROOT/'docs/versiones/r6_checkpoint/r6_final_plan.json'
R13PLAN=ROOT/'docs/versiones/r13_checkpoint/r8_final_plan.json'
VARS=['RH','T','U','V'];PREFIX=tuple(f'r{i}_' for i in range(7,15))

def path(n,f=None):
    repro=n.startswith('repro:'); n=n.removeprefix('repro:'); key=f'full_{n}' if f is None else f'{n}_f{f}'
    roots=[ROOT/'pc2060_repro',ROOT/'pc2060_repro/train/runs',ROOT/'pc2060_repro/runs'] if repro else [RUNS]
    found=[r/key for r in roots if (r/key).is_dir()]
    if len(found)>1:raise ValueError(f'Ruta reproducida ambigua: {key}: {found}')
    return found[0] if found else roots[0]/key

def pred(n,f,t):
    p=path(n,f); conf=json.loads((p/'args.json').read_text()); _,v,_,_=masks(t,f)
    if conf.get('legacy') or not (p/'DONE').exists():raise ValueError(f'No forward/DONE: {p}')
    if 'fold' in conf and conf['fold']!=f:raise ValueError(f'Fold incorrecto: {p}')
    if conf.get('full'):raise ValueError(f'Full en validación: {p}')
    assert np.array_equal(np.load(p/'val_times.npy').astype(str),t[v]),str(p)
    a=np.load(p/'val_pred.npy',mmap_mode='r');assert a.shape==(v.sum(),70,35,4),str(p)
    return a

def loadplan(p,repro=False):
    x=json.loads(p.read_text())['candidates']['selected']; ns=[n.removeprefix('full_') for n in x['names']]
    ns=[('repro:'+n if repro and n.startswith(('n_','r6_')) else n) for n in ns]
    return ns,np.asarray(x['weights'],float),np.asarray(x['bias'],float)

def wind(X):return X[:,6:11,4:9,2:4].mean((1,2))
def regimes(X,q):
    u=wind(X);return (2*(np.linalg.norm(u,axis=1)>q)+(u[:,0]<0)).astype(int)

def gram(names,f,t,Y,reg,z):
    _,v,_,_=masks(t,f); tt=t[v]; yy=Y[v]; rr=reg[v]; hh=hour(tt); pp=[pred(n,f,t) for n in names]; K=len(names)
    G=np.zeros((4,8,3,4,K,K),float); M=np.zeros((4,8,3,4,K),float); N=np.zeros((4,8,3),int)
    for g in range(4):
        for h in range(8):
            ii=np.flatnonzero((rr==g)&(hh==3*h))
            for j in range(3):
                pix=np.flatnonzero(z.ravel()==j);N[g,h,j]=len(ii)*len(pix)
                if not len(pix):continue
                for k in range(0,len(ii),4):
                    ix=ii[k:k+4];target=yy[ix].reshape(len(ix),2450,4)[:,pix,:]
                    E=np.stack([(p[ix].reshape(len(ix),2450,4)[:,pix,:]-target).reshape(-1,4) for p in pp])
                    if not np.isfinite(E).all():raise ValueError('Predicciones no finitas')
                    for u in range(4):
                        a=np.ascontiguousarray(E[:,:,u],dtype=np.float64);G[g,h,j,u]+=a@a.T;M[g,h,j,u]+=a.sum(1)
    return G,M,N

def simplex(x):
    u=np.sort(x)[::-1]; css=np.cumsum(u)-1; k=np.flatnonzero(u-css/np.arange(1,len(u)+1)>0)[-1];return np.maximum(x-css[k]/(k+1),0)

def opt(G,p,lam):
    g=G/max(np.diag(G).mean(),1e-12); A=g+lam*np.eye(len(p)); L=max(np.abs(A).sum(1).max(),1e-8)
    x=p.copy();y=x.copy();a=1.
    for _ in range(400):
        u=simplex(y-(A@y-lam*p)/L);b=(1+np.sqrt(1+4*a*a))/2
        if np.linalg.norm(u-x)<1e-8: return u/u.sum()
        y=u+((a-1)/b)*(u-x);x=u;a=b
    return x/x.sum()

def sub(data,ids):
    G,M,N=data;return G[...,ids,:][...,ids],M[...,ids],N

def fit(data,ids,mode,prior):
    G,M,N=sub(data,ids);k=len(ids); W=np.empty((4,8,3,4,k)); B=np.zeros(W.shape[:-1]); gg=G.sum((0,1,2))
    if mode=='equal':return np.broadcast_to(prior,W.shape).copy(),B
    glob=np.stack([opt(g,prior,.8) for g in gg]);W[:]=glob
    if mode=='variable':return W,B
    if mode=='hour_height':
        for h in range(8):
            for z in range(3):
                if N[:,h,z].sum(): W[:,h,z]=np.stack([opt(G[:,h,z,v].sum(0),glob[v],4.) for v in range(4)])
    elif mode=='regime':
        for q in range(4):
            # Shrink strongly for rare groups; require 12 distinct evaluation hours (approx by cell count).
            count=N[q].sum()/2450
            if count>=12:
                lam=4*max(1,40/count);W[q]=np.stack([opt(G[q,:,:,v].sum((0,1)),glob[v],lam) for v in range(4)])
    else:raise ValueError(mode)
    return W,B

def metrics(data,ids,w,b,like=False):
    G,M,N=sub(data,ids)
    if like:G,M,N,w,b=G[3:4],M[3:4],N[3:4],w[3:4],b[3:4]
    if not N.sum():return float('nan'),np.full(4,np.nan)
    s=np.einsum('ghzvi,ghzvij,ghzvj->v',w,G,w,optimize=True)+2*np.einsum('ghzv,ghzvi,ghzvi->v',b,M,w)+np.einsum('ghzv,ghzv,ghz->v',b,b,N)
    rm=np.sqrt(np.maximum(s/N.sum(),0));return float(1-(rm/REF).mean()),rm

def family(n):
    c=json.loads((path(n,2)/'args.json').read_text()); k=c.get('arch_r6') or c.get('arch_r4') or c.get('kind') or ('convlstm' if c.get('convlstm') else 'swin' if c.get('swin') else 'xattn' if c.get('xattn') else 'cnn')
    # Same family even if distillation, seed, U-Net fine stage changed.
    return k

def spec(names,ids,w,b):
    keep=(w>0).any((0,1,2,3));w=w[...,keep];return {'members':[names[i] for i,a in zip(ids,keep) if a],'weights':w.tolist(),'bias':b.tolist()}

def combine(P,ts,reg,z,w,b):
    out=np.empty((len(ts),70,35,4),np.float32); hh=hour(ts)//3
    for k in range(0,len(ts),8):
        ix=np.arange(k,min(k+8,len(ts))); tmp=np.empty((len(ix),2450,4),np.float32)
        for j in range(3):
            pix=np.flatnonzero(z.ravel()==j);tmp[:,pix,:]=b[reg[ix],hh[ix],j,None,:]
            for i,p in enumerate(P):tmp[:,pix,:]+=p[ix].reshape(len(ix),2450,4)[:,pix,:]*w[reg[ix],hh[ix],j,:,i][:,None,:].astype(np.float32)
        out[ix]=tmp.reshape(-1,70,35,4)
    assert np.isfinite(out).all();out[...,0]=out[...,0].clip(0,100);return out

def export(planpath):
    plan=json.loads(planpath.read_text());te=np.load(ROOT/'data/test.npz');t=te['times'].astype(str);reg=regimes(te['X'],plan['threshold']);z=np.digitize(np.load(ROOT/'data/static.npz')['dem'],[1000,3000]);sample=pd.read_csv(ROOT/'data/sample_submission.csv'); parts=sample.id.str.split('_',expand=True);ti=parts[0].map({k:i for i,k in enumerate(t)});r,c=parts[1].astype(int),parts[2].astype(int)
    assert len(sample)==646800 and sample.id.is_unique and ti.notna().all() and r.between(0,69).all() and c.between(0,34).all()
    for label,x in plan['candidates'].items():
        paths=[path(n)/'test_pred.npy' for n in x['members']];missing=[str(p) for p in paths if not p.exists() or not (p.parent/'DONE').exists()]
        if missing:print('OMITIDO',label,'faltan',missing,flush=True);continue
        P=[np.load(p,mmap_mode='r') for p in paths]; assert all(p.shape==(len(t),70,35,4) for p in P)
        w,b=np.array(x['weights']),np.array(x['bias']);assert np.allclose(w.sum(-1),1) and (w>=0).all()
        y=combine(P,t,reg,z,w,b); df=sample.copy();df[VARS]=y[ti.to_numpy(),r.to_numpy(),c.to_numpy()];out=RUNS/f'submission_{planpath.stem}_{label}.csv';df.to_csv(out,index=False,float_format='%.5f');print(out,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=27);p.add_argument('--tag',default='r14_pre');p.add_argument('--submission',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        if a.submission:return export(a.submission)
        tr=np.load(ROOT/'data/train.npz');t=tr['times'].astype(str);X=tr['X'];Y=tr['Y'];z=np.digitize(np.load(ROOT/'data/static.npz')['dem'],[1000,3000]);m,_,_,_=masks(t,2);q=float(np.quantile(np.linalg.norm(wind(X[m & (hour(t)%3==0)]),axis=1),2/3));reg=regimes(X,q)
        old,w6,b6=loadplan(R6PLAN); rep,w13,b13=loadplan(R13PLAN,True)
        new=[d.parent.name[:-3] for d in sorted(RUNS.glob('*_f0/DONE')) if d.parent.name.startswith(PREFIX) and 'ctrl_' not in d.parent.name]
        valid=[];bad={}
        for n in dict.fromkeys(old+rep+new):
            try:
                for f in (2,1,0):pred(n,f,t)
                valid.append(n)
            except Exception as e:bad[n]=str(e)
        print('Validos',len(valid),'excluidos',bad,flush=True); (RUNS/f'{a.tag}_inventory.json').write_text(json.dumps({'valid':valid,'excluded':bad},indent=2))
        if not set(old)<=set(valid):raise RuntimeError('Faltan originales del campeón R6; revisar inventario. No se reemplazan con repro.')
        if a.check:return
        names=valid; index={n:i for i,n in enumerate(names)}; fresh=[n for n in names if n.startswith(PREFIX) and n!='r8_moe_ctrl']; later=[n for n in fresh if n.startswith('r14_') and 'ctrl_' not in n]; oldnew=[n for n in fresh if not n.startswith('r14_')]; physical=[n for n in oldnew if n.startswith(('r8_','r9_'))]; dist=[n for n in oldnew if n.startswith(('r10_','r11_','r12_','r13_'))]; pool13=[n for n in rep if n.startswith('repro:')]+(['r8_moe_ctrl'] if 'r8_moe_ctrl' in names else [])
        groups={'R6':old,'R6_plus_R8R13':old+[n for n in oldnew if not n.startswith('r7_')], 'R6_plus_R7':old+[n for n in oldnew if n.startswith('r7_')],'R6_plus_physical':old+physical,'R6_plus_distill':old+dist,'R6_plus_R14':old+later,'R6_plus_all':old+fresh, 'R14_only':later}
        # Historical pools must remain intact: never silently substitute or renormalize.
        if set(rep)<=set(names):
            groups['R13_repro']=rep;groups['R13_plus_R14']=rep+later
        else:
            print('OMITIDO R13_repro/R13_plus_R14: faltan miembros validados', sorted(set(rep)-set(names)), flush=True)
        if len(pool13)==13 and set(pool13)<=set(names):
            groups['repro13']=pool13
        elif pool13:
            print('OMITIDO repro13: pool incompleto o con miembros excluidos', sorted(set(pool13)-set(names)), flush=True)
        # Family substitution is fixed by correspondence, not by observed scores.
        pairs={'r6_moe':['r12_moe_unet_distill'],'r6_operator_long':['r11_operator_distill'],'r6_warp':['r11_warp_distill'],'r6_dilated':['r11_dilated_distill'],'r6_pyramid':['r11_pyramid_distill']}
        replacement=[n for n in old if n not in pairs or not set(pairs[n])<=set(names)]; replacement+= [x for n,ls in pairs.items() if n in old and set(ls)<=set(names) for x in ls]
        groups['R6_replace_distill']=replacement
        compact=['r12_moe_unet_distill','r11_operator_distill','r11_dilated_distill','r11_pyramid_distill','r8_warp_oro']
        if set(compact)<=set(names):groups['compact5']=compact
        groups={k:list(dict.fromkeys(v)) for k,v in groups.items() if v and (k not in ('R6_plus_R14','R13_plus_R14') or later)}
        # Defensive invariant: exclude any optional group containing unvalidated members.
        for group, ns in list(groups.items()):
            missing=sorted(set(ns)-set(index))
            if missing:
                if group=='R6':raise RuntimeError(f'R6 incompleto: {missing}')
                print('OMITIDO',group,'miembros no validados:',missing,flush=True)
                del groups[group]
        # Avoid identical group comparisons; preserve deterministic order.
        seen=set();groups={k:v for k,v in groups.items() if not (tuple(sorted(v)) in seen or seen.add(tuple(sorted(v))))}
        G={f:gram(names,f,t,Y,reg,z) for f in (2,1)};rows=[]; choices=[]
        for group,ns in groups.items():
            ids=[index[n] for n in ns];ff=[family(n) for n in ns]
            for priorname,prior in [('member',np.ones(len(ids))/len(ids)),('family',np.array([1/(len(set(ff))*ff.count(x)) for x in ff]))]:
                for mode in ['equal','variable','hour_height','regime']:
                    w,b=fit(G[2],ids,mode,prior); s1,rr=metrics(G[1],ids,w,b);like,_=metrics(G[1],ids,w,b,True);s2,_=metrics(G[2],ids,w,b)
                    row=dict(group=group,prior=priorname,mode=mode,members=len(ids),selection_f1=s1,f1_like=like,f2_fit=s2,**{f'f1_{v}':float(x) for v,x in zip(VARS,rr)})
                    rows.append(row);choices.append((row,ids,prior))
            print('F1',group,max(x['selection_f1'] for x in rows if x['group']==group),flush=True)
        ranked=sorted(choices,key=lambda x:x[0]['selection_f1'],reverse=True);chosen=ranked[0];(RUNS/f'{a.tag}_selection.json').write_text(json.dumps(chosen[0],indent=2));pd.DataFrame(rows).to_csv(RUNS/f'{a.tag}_candidates.csv',index=False)
        # F0 only after locking all selection decisions.
        G[0]=gram(names,0,t,Y,reg,z); pooled=tuple(x+y for x,y in zip(G[2],G[1]));reports=[];final={}
        def report(label,ids,w,b,row):
            s0,rm=metrics(G[0],ids,w,b);like,_=metrics(G[0],ids,w,b,True);reports.append(dict(candidate=label,**row,fold0=s0,f0_like=like,**dict(zip(VARS,rm))));return spec(names,ids,w,b)
        for label,ns,w,b in [('R6_frozen',old,w6,b6),('R13_frozen',rep,w13,b13)]:
            if set(ns)<=set(names):
                ids=[index[n] for n in ns]; w=np.broadcast_to(w,(4,*w.shape));b=np.broadcast_to(b,(4,*b.shape));report(label,ids,w,b,{'members':len(ids),'f1_refit_diagnostic':metrics(G[1],ids,w,b)[0]})
        for group in groups:
            row,ids,prior=next(x for x in ranked if x[0]['group']==group);w,b=fit(pooled,ids,row['mode'],prior);sp=report(group,ids,w,b,row)
            if group==chosen[0]['group']:final['selected']=sp
        # Keep a fixed 50/50 R6 plus selected; align different member sets.
        x=final['selected'];ids=sorted(set([index[n] for n in x['members']]+[index[n] for n in old])); w=np.zeros((4,8,3,4,len(ids)));b=.5*np.asarray(x['bias'])+.5*b6
        for i,n in enumerate(x['members']):w[...,ids.index(index[n])]+=.5*np.asarray(x['weights'])[...,i]
        for i,n in enumerate(old):w[...,ids.index(index[n])]+=.5*w6[...,i]
        final['conservative']=report('conservative',ids,w,b,{'members':len(ids)})
        plan={'threshold':q,'protocol':'F2 fit, F1 selection, F2+F1 refit, F0 diagnostic; regime threshold fixed in F2 train only','chosen':chosen[0],'candidates':final};(RUNS/f'{a.tag}_plan.json').write_text(json.dumps(plan,indent=2));pd.DataFrame(reports).to_csv(RUNS/f'{a.tag}_report.csv',index=False);print(pd.DataFrame(reports).to_string(index=False),flush=True)
if __name__=='__main__':main()
