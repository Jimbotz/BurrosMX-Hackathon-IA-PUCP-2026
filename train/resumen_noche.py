"""Score exacto (horas 3h y denominadores fijos), ensamble convexo y calibración descriptiva."""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'train/runs'; sys.path.insert(0,str(ROOT))
from cpu_noche import masks,score,REF
from modelo import hour

def load_fold(name,f,t):
    p=RUNS/f'{name}_f{f}'; conf=json.loads((p/'args.json').read_text()); m,v,_,_=masks(t,f)
    if conf.get('legacy') and f!=0: raise ValueError(f'{name}: fold {f} legacy no es prospectivo')
    if not (p/'val_times.npy').exists() and f!=0: raise ValueError(f'{name}: no consta protocolo forward en fold {f}')
    if (p/'val_times.npy').exists(): assert np.array_equal(np.load(p/'val_times.npy').astype(str),t[v]), p
    pred=np.load(p/'val_pred.npy',mmap_mode='r'); assert pred.shape==(v.sum(),70,35,4),p
    return pred,v

def weights_from_gram(G,lam=.03):
    k=G.shape[0]; prior=np.ones(k)/k; norm=max(np.diag(G).mean(),1e-8); G=G/norm
    opt=minimize(lambda w:w@G@w+lam*np.sum((w-prior)**2),prior,jac=lambda w:2*G@w+2*lam*(w-prior),bounds=[(0,1)]*k,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(k)}],method='SLSQP',options={'ftol':1e-11,'maxiter':300});
    if not opt.success: raise RuntimeError(opt.message)
    return opt.x

def fit_weights(names,t,Y):
    k=len(names); G=np.zeros((4,k,k),np.float64); counts=0
    for f in [2,1]:
        pp=[load_fold(n,f,t)[0] for n in names]; _,v,_,_=masks(t,f); target=Y[v]; sel=np.flatnonzero(hour(t[v])%3==0)
        for ix in np.array_split(sel,max(1,len(sel)//8)):
            for j in range(4):
                err=np.stack([(p[ix,:,:,j]-target[ix,:,:,j]).ravel() for p in pp],0).astype(np.float64); G[j]+=err@err.T/REF[j]**2
            counts+=len(ix)*2450
    return np.stack([weights_from_gram(g/counts) for g in G],1)

def blend(names,w,f,t,Y):
    _,v,_,_=masks(t,f); P=np.zeros_like(Y[v]);
    for i,n in enumerate(names): P+=load_fold(n,f,t)[0]*w[i].astype(np.float32)
    P[...,0]=P[...,0].clip(0,100); return P,Y[v],t[v]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--blend',nargs='+'); p.add_argument('--submission',action='store_true'); a=p.parse_args()
    if a.submission:
        w=json.loads((RUNS/'noche_weights.json').read_text()); t=np.load(ROOT/'data/test.npz')['times'].astype(str); P=np.zeros((len(t),70,35,4),np.float32)
        for n,ww in w.items():
            pred=np.load(RUNS/n/'test_pred.npy',mmap_mode='r'); assert pred.shape==P.shape; P+=pred*np.asarray(ww,np.float32)
        assert np.isfinite(P).all(); P[...,0]=P[...,0].clip(0,100); sample=pd.read_csv(ROOT/'data/sample_submission.csv'); parts=sample.id.str.split('_',expand=True); ti=parts[0].map({k:i for i,k in enumerate(t)}); assert ti.notna().all() and sample.id.is_unique; r,c=parts[1].astype(int),parts[2].astype(int); sample[['RH','T','U','V']]=P[ti.to_numpy(),r.to_numpy(),c.to_numpy(),:]; sample.to_csv(RUNS/'submission_noche.csv',index=False,float_format='%.5f'); print('CSV:',len(sample),RUNS/'submission_noche.csv'); return
    tr=np.load(ROOT/'data/train.npz'); t=tr['times'].astype(str); Y=tr['Y']; rows=[]
    for pth in sorted(RUNS.glob('*/val_pred.npy')):
        name=pth.parent.name
        if '_f' not in name or not name.rsplit('_f',1)[1].isdigit():continue
        n,f=name.rsplit('_f',1); f=int(f)
        try:
            P,v=load_fold(n,f,t); s=score(P,Y[v],t[v]); rows.append({'name':n,'fold':f,'score':s['val'],**dict(zip(['RH','T','U','V'],s['rmse']))})
        except Exception as e: print('Ignorado',name,str(e))
    if rows:
        df=pd.DataFrame(rows); df.to_csv(RUNS/'resumen_noche.csv',index=False); print(df.to_string(index=False)); print('\nScores por fold:'); print(df.pivot(index='name',columns='fold',values='score').to_string())
    if a.blend:
        names=a.blend; w=fit_weights(names,t,Y); print('Pesos por variable ajustados solo con folds 2 y 1:'); print(pd.DataFrame(w,index=names,columns=['RH','T','U','V']))
        P,y,tt=blend(names,w,0,t,Y); print('Holdout fold 0 (no usado para pesos):',score(P,y,tt)); P0,_,_=blend(names,np.ones_like(w)/len(names),0,t,Y); print('Promedio uniforme holdout:',score(P0,y,tt))
        (RUNS/'noche_weights.json').write_text(json.dumps({'full_'+n:w[i].tolist() for i,n in enumerate(names)},indent=2)); print('Guardado noche_weights.json; entrenar full de TODOS los miembros antes de --submission')
        # Cuantiles residuales calibrados con folds 1/2 (marginales por hora y variable), evaluar cobertura en 0.
        resid=[]; hours=[]
        for f in [2,1]:
            pr,yr,trr=blend(names,w,f,t,Y); resid.append(yr-pr); hours.append(hour(trr))
        er=np.concatenate(resid); hh=np.concatenate(hours); q=np.stack([np.quantile(er[hh==h], [.1,.9],axis=(0,1,2)) for h in range(24)]).astype(np.float32)
        lo=P+q[hour(tt),0,None,None,:]; hi=P+q[hour(tt),1,None,None,:]; print('Cobertura P10-P90 marginal holdout:',((y>=lo)&(y<=hi)).mean((0,1,2))); print('No es probabilidad calibrada de helada; requiere datos y evaluación adicional.'); np.save(RUNS/'intervalos_residuales.npy',q)
if __name__=='__main__': main()
