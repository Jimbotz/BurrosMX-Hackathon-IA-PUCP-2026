"""Selección prospectiva de ensambles con grupos de hora/elevación. Solo datos oficiales.
Gram de errores permite evaluar muchas combinaciones sin guardar nuevas predicciones.
F2 ajusta; F1 selecciona; F0 exploratorio. El test nunca se usa para elegir.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from resumen_noche import load_fold
from cpu_noche import masks,REF
from modelo import hour
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs'; VARS=['RH','T','U','V']
CORE=['n_recent14','n_convlstm','n_ref96','n_metric96','n_window','n_metric96_s1']
R1=CORE+['n_boost','n_climwind','n_ridge_closer','n_ridge']

def discover(t, include):
    names=[]
    for p in sorted(RUNS.glob('*_f0/DONE')):
        n=p.parent.name[:-3]
        if not n.startswith(('n_','r2_','r3_','r4_')) or (not include and n.startswith(('r3_','r4_'))):continue
        if not all((RUNS/f'{n}_f{f}'/'DONE').exists() for f in [0,1,2]):continue
        # Every included model must have valid, timestamp-aligned predictions in all folds.
        for f in [0,1,2]:load_fold(n,f,t)
        names.append(n)
    return names

def zones(dem):return np.digitize(dem,[1000,3000]).astype(int)
def gram(names,f,t,Y,z):
    _,v,_,_=masks(t,f); yy=Y[v]; hh=hour(t[v]); pp=[load_fold(n,f,t)[0] for n in names]; k=len(pp)
    G=np.zeros((8,3,4,k,k),np.float64); M=np.zeros((8,3,4,k),np.float64); N=np.zeros((8,3),np.int64)
    for h in range(8):
        ix=np.flatnonzero(hh==h*3)
        for j in range(3):
            pix=np.flatnonzero(z.ravel()==j); N[h,j]=len(ix)*len(pix)
            if not len(pix):continue
            for start in range(0,len(ix),6):
                it=ix[start:start+6]
                target=yy[it].reshape(len(it),2450,4)[:,pix,:]
                # vectorized per model / time chunk, bounded memory
                e=np.stack([(p[it].reshape(len(it),2450,4)[:,pix,:]-target).reshape(-1,4) for p in pp]).astype(np.float64)
                if not np.isfinite(e).all():raise ValueError('prediccion no finita')
                for u in range(4):
                    a=e[:,:,u];G[h,j,u]+=a@a.T;M[h,j,u]+=a.sum(1)
    return G,M,N

def pooled(a,b):return tuple(x+y for x,y in zip(a,b))

def opt(g,prior,lam):
    g=g/max(np.diag(g).mean(),1e-12);k=len(prior)
    s=minimize(lambda w:w@g@w+lam*np.sum((w-prior)**2),prior,jac=lambda w:2*g@w+2*lam*(w-prior),bounds=[(0,1)]*k,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(k)}],method='SLSQP',options={'ftol':1e-10,'maxiter':200})
    if not s.success:
        print('Aviso SLSQP: usando prior',s.message,flush=True);return prior.copy()
    w=np.clip(s.x,0,1);w[w<.003]=0
    return w/w.sum()

def subset(g,ids):return g[...,ids,:][...,ids]
def family(n):
    p=RUNS/f'{n}_f2'/'args.json'; c=json.loads(p.read_text())
    if c.get('arch_r4'):return c['arch_r4']+'_r4'
    if c.get('kind'):return c['kind']+('_physics' if c.get('physics') else '')
    if c.get('dewpoint'):return 'dew'
    if c.get('convlstm'):return 'convlstm'
    if c.get('swin'):return 'window'
    if c.get('tattn'):return 'temporal'
    if c.get('xattn'):return 'cross'
    return 'cnn'

def prior_for(names,mode):
    if mode=='equal':return np.ones(len(names))/len(names)
    ff=[family(n) for n in names];return np.array([1/(len(set(ff))*ff.count(f)) for f in ff])

def fit(data,ids,mode,lam,local_lam,shrink,prior):
    G,M,N=data; g=subset(G,ids); m=M[...,ids];k=len(ids);w=np.zeros((8,3,4,k)); b=np.zeros((8,3,4))
    global_g=g.sum((0,1)); glob=np.stack([prior if lam is None else opt(global_g[v],prior,lam) for v in range(4)])
    cache={}
    for h in range(8):
        for z in range(3):
            if mode=='global': gg=global_g;mm=m.sum((0,1));nn=N.sum()
            elif mode=='hour':gg=g[h].sum(0);mm=m[h].sum(0);nn=N[h].sum()
            elif mode=='height':gg=g[:,z].sum(0);mm=m[:,z].sum(0);nn=N[:,z].sum()
            else:gg=g[h,z];mm=m[h,z];nn=N[h,z]
            for v in range(4):
                key=(h if mode in ('hour','hour_height') else -1,z if mode in ('height','hour_height') else -1,v)
                if key not in cache:cache[key]=glob[v] if mode=='global' or nn==0 else opt(gg[v],glob[v],local_lam)
                a=cache[key]
                w[h,z,v]=a
                b[h,z,v]=-shrink*(mm[v]@a)/max(nn,1)
    return w,b

def eval_gram(data,ids,w,b):
    G,M,N=data;g=subset(G,ids);m=M[...,ids]
    mse=np.einsum('hzvi,hzvij,hzvj->v',w,g,w)+2*np.einsum('hzv,hzvi,hzvi->v',b,m,w)+np.einsum('hzv,hzv,hz->v',b,b,N)
    r=np.sqrt(np.maximum(mse/N.sum(),0));return float(1-(r/REF).mean()),r

def fixed(names,weights):
    w=np.array([weights.get('full_'+n,[0]*4) for n in names],float).T
    if np.any(w.sum(1)<=0):raise ValueError('pesos base invalidos')
    return np.broadcast_to(w[:, :]/w.sum(1,keepdims=True),(8,3,4,len(names))).copy(),np.zeros((8,3,4))

def combine(preds,t,z,w,b):
    """Predicciones de miembros en unidades físicas; cada miembro puede ser memmap."""
    out=np.empty((len(t),70,35,4),np.float32);hh=hour(t)//3;zf=z.ravel()
    for start in range(0,len(t),12):
        ix=np.arange(start,min(start+12,len(t))); tmp=np.zeros((len(ix),2450,4),np.float32)
        for j in range(3):
            pix=np.flatnonzero(zf==j)
            if not len(pix):continue
            tmp[:,pix,:]=b[hh[ix],j][:,None,:]
            for i,p in enumerate(preds):
                ww=w[hh[ix],j,:,i].astype(np.float32)
                if np.any(ww):tmp[:,pix,:]+=p[ix].reshape(len(ix),2450,4)[:,pix,:]*ww[:,None,:]
        out[ix]=tmp.reshape(len(ix),70,35,4)
    out[...,0]=out[...,0].clip(0,100)
    if not np.isfinite(out).all():raise ValueError('ensamble no finito')
    return out

def exact(names,ids,w,b,f,t,Y,z):
    _,v,_,_=masks(t,f); tt=t[v];pp=[load_fold(names[i],f,t)[0] for i in ids];p=combine(pp,tt,z,w,b);sel=hour(tt)%3==0
    r=np.sqrt(np.mean((p[sel]-Y[v][sel])**2,axis=(0,1,2),dtype=np.float64));return float(1-(r/REF).mean()),r

def spec(names,ids,w,b):
    use=np.any(w>0,axis=(0,1,2)); w=w[...,use]; return {'names':['full_'+names[i] for i,ok in zip(ids,use) if ok],'weights':w.tolist(),'bias':b.tolist(),'weights_model_max':w.max((0,1,2)).tolist()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--include-r3',action='store_true');p.add_argument('--tag',default='r4_final');p.add_argument('--threads',type=int,default=4);p.add_argument('--submission',type=Path);a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        if a.submission: return export(a.submission)
        tr=np.load(ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];z=zones(np.load(ROOT/'data/static.npz')['dem']);names=discover(t,a.include_r3)
        if not set(R1).issubset(names):raise ValueError('faltan corridas originales')
        print('Modelos completos:',len(names),flush=True);G={}
        for f in [2,1,0]:G[f]=gram(names,f,t,Y,z);print('Gram fold',f,'OK',flush=True)
        allids=list(range(len(names)));orig=[names.index(n) for n in names if not n.startswith(('r3_','r4_'))];r1=[names.index(n) for n in R1];core=[names.index(n) for n in CORE]
        diag=np.diagonal(G[2][0].sum((0,1)),axis1=-2,axis2=-1); rank=1-(np.sqrt(diag/G[2][2].sum())/REF[:,None]).mean(0)
        best15=sorted(set(np.argsort(rank)[-15:].tolist()+[names.index(n) for n in R1 if n in names and ('ridge' in n or 'boost' in n or 'climwind' in n)]))
        groups={'core6':core,'r1':r1,'r2':orig,'r3only':[i for i,n in enumerate(names) if not n.startswith('r4_')],'all':allids,'top15_div':best15,'r4only':[i for i,n in enumerate(names) if n.startswith('r4_')]}
        groups={k:v for k,v in groups.items() if v}
        if 'r4only' not in groups:raise ValueError('No hay nuevas configuraciones R4 completas en 3 folds')
        rows=[]; candidates=[]
        for group,ids in groups.items():
            ns=[names[i] for i in ids]
            for prior_name in ['equal','family']:
                prior=prior_for(ns,prior_name)
                for lam in [None,.05,.2,.6]:
                    w,b=fit(G[2],ids,'global',lam,1,0,prior);s,r=eval_gram(G[1],ids,w,b)
                    row=dict(group=group,prior=prior_name,mode='global',lam=lam,local_lam=1,shrink=0,selection_f1=s)
                    rows.append(row);candidates.append((row,ids,prior))
        # Local variants of all models, and R2-only (if R3 present), with conservative shrinkage.
        for group in ['all','r3only','r4only']:
            ids=groups[group];ns=[names[i] for i in ids];prior=prior_for(ns,'equal')
            for mode in ['hour','height','hour_height']:
                for local_lam in [.2,1.,3.]:
                    w,b_full=fit(G[2],ids,mode,.2,local_lam,1.,prior)
                    for shrink in [0.,.25,.5]:
                        b=b_full*shrink;s,r=eval_gram(G[1],ids,w,b)
                        row=dict(group=group,prior='equal',mode=mode,lam=.2,local_lam=local_lam,shrink=shrink,selection_f1=s);rows.append(row);candidates.append((row,ids,prior))
        ranked=sorted(candidates,key=lambda x:x[0]['selection_f1'],reverse=True);pd.DataFrame(rows).sort_values('selection_f1',ascending=False).to_csv(RUNS/f'{a.tag}_candidates.csv',index=False)
        print(pd.DataFrame([x[0] for x in ranked[:15]]).to_string(index=False),flush=True)
        # Best global and best local chosen before looking at F0.
        select={'global':next(x for x in ranked if x[0]['mode']=='global'),'adaptive':next(x for x in ranked if x[0]['mode']!='global')}
        final={}; reports=[];pool=pooled(G[1],G[2])
        for label,(row,ids,prior) in select.items():
            w,b=fit(pool,ids,row['mode'],row['lam'],row['local_lam'],row['shrink'],prior)
            s,r=exact(names,ids,w,b,0,t,Y,z); reports.append(dict(candidate=label,**row,fold0=s,**dict(zip(VARS,r))));final[label]=spec(names,ids,w,b)
        # Fixed baselines (R2 weights used f1/f2 for fitting, only report f0).
        old=json.loads((RUNS/'pesos_ronda2.json').read_text());w,b=fixed(names,old);s,r=exact(names,allids,w,b,0,t,Y,z);reports.append(dict(candidate='R2_original',fold0=s,**dict(zip(VARS,r))))
        r3=json.loads((RUNS/'r3_final_plan.json').read_text())['candidates']['adaptive']; r3ids=[names.index(n.removeprefix('full_')) for n in r3['names']]; rw=np.asarray(r3['weights']); rb=np.asarray(r3['bias']); ss,rr=exact(names,r3ids,rw,rb,0,t,Y,z); reports.append(dict(candidate='R3_original',fold0=ss,**dict(zip(VARS,rr))))
        for label,ids in [('core6',core),('r1_uniforme',r1)]:
            w=np.ones((8,3,4,len(ids)))/len(ids);b=np.zeros((8,3,4));s,r=exact(names,ids,w,b,0,t,Y,z);reports.append(dict(candidate=label,fold0=s,**dict(zip(VARS,r))));final[label]=spec(names,ids,w,b)
        plan={'protocol':'forward f2 fit -> f1 selection; f1+f2 refit -> exploratory f0','elevation_edges':[1000,3000],'hour_groups':'UTC hour // 3','candidates':final}
        dest=RUNS/f'{a.tag}_plan.json';dest.write_text(json.dumps(plan,indent=2));pd.DataFrame(reports).to_csv(RUNS/f'{a.tag}_report.csv',index=False); print(pd.DataFrame(reports).to_string(index=False));print('Plan:',dest,flush=True)
        print('Selección aproximada sin recortar RH; score f0 exacto con recorte. No es prueba ciega ni predicción del leaderboard.')

def export(plan_path):
    spec=json.loads(plan_path.read_text());t=np.load(ROOT/'data/test.npz')['times'].astype(str);z=zones(np.load(ROOT/'data/static.npz')['dem']);sample=pd.read_csv(ROOT/'data/sample_submission.csv');parts=sample.id.str.split('_',expand=True);ti=parts[0].map({k:i for i,k in enumerate(t)});r=parts[1].astype(int);c=parts[2].astype(int)
    assert len(sample)==646800 and sample.id.is_unique and ti.notna().all() and r.between(0,69).all() and c.between(0,34).all()
    for label,x in spec['candidates'].items():
        paths=[RUNS/n/'test_pred.npy' for n in x['names']]; missing=[str(p) for p in paths if not p.exists() or not (p.parent/'DONE').exists()]
        if missing:print('OMITIDO',label,'faltan',missing,flush=True);continue
        preds=[np.load(p,mmap_mode='r') for p in paths];assert all(p.shape==(len(t),70,35,4) for p in preds)
        w=np.array(x['weights']);b=np.array(x['bias']);assert np.allclose(w.sum(-1),1) and np.all(w>=0)
        P=combine(preds,t,z,w,b);df=sample.copy();df[VARS]=P[ti.to_numpy(),r.to_numpy(),c.to_numpy(),:];dest=RUNS/f'submission_{plan_path.stem}_{label}.csv';df.to_csv(dest,index=False,float_format='%.5f');print('CSV',label,len(df),dest,flush=True)
if __name__=='__main__':main()
