"""Evalúa ensambles sin reentrenar, usando predicciones guardadas y Gram de errores."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from resumen_noche import load_fold,weights_from_gram
from cpu_noche import masks,REF
from modelo import hour
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'train/runs'
CORE=['n_recent14','n_convlstm','n_ref96','n_metric96','n_window','n_metric96_s1']
EXTRA=['n_boost','n_climwind','n_ridge_closer','n_ridge']

def gram(names,f,t,Y):
    pp=[load_fold(n,f,t)[0] for n in names]; _,v,_,_=masks(t,f); yy=Y[v]; sel=np.flatnonzero(hour(t[v])%3==0)
    if not len(sel): raise ValueError('fold vacío')
    k=len(names); G=np.zeros((4,k,k),np.float64)
    for start in range(0,len(sel),8):
        ix=sel[start:start+8]
        for j in range(4):
            err=np.stack([(p[ix,:,:,j]-yy[ix,:,:,j]).ravel() for p in pp]).astype(np.float64)
            if not np.isfinite(err).all(): raise ValueError('predicciones no finitas')
            G[j]+=err@err.T
    return G/(len(sel)*2450),len(sel)*2450

def fit(G,idx,lam):
    return np.stack([weights_from_gram(g[np.ix_(idx,idx)],lam) for g in G],axis=1)

def evaluate(G,idx,w):
    r=np.sqrt(np.maximum([w[:,j]@G[j][np.ix_(idx,idx)]@w[:,j] for j in range(4)],0)); return float(1-(r/REF).mean()),r

def main():
    p=argparse.ArgumentParser();p.add_argument('--include-r2',action='store_true');p.add_argument('--export',action='store_true',help='exporta pesos a diagnostico_weights.json; no cambia noche_weights.json');a=p.parse_args()
    names=CORE+EXTRA
    if a.include_r2:
        names+=sorted({q.parent.name.rsplit('_f',1)[0] for q in RUNS.glob('r2_*_f0/DONE') if all((RUNS/(q.parent.name.rsplit('_f',1)[0]+f'_f{f}')/'DONE').exists() for f in [0,1,2])})
    for n in names:
        for f in [0,1,2]:
            if not (RUNS/f'{n}_f{f}'/'DONE').is_file(): raise FileNotFoundError(f'{n}_f{f}: falta DONE')
    tr=np.load(ROOT/'data/train.npz'); t=tr['times'].astype(str); Y=tr['Y']; G={}; counts={}
    # Fit on f2 -> evaluate f1; f0 not used until choice is fixed.
    for f in [2,1]: G[f],counts[f]=gram(names,f,t,Y)
    sets={'core6':list(range(6)), 'core6_boost':list(range(7)), 'todos':list(range(len(names)))}
    if a.include_r2 and len(names)>10: sets['core6_boost_r2']=list(range(7))+list(range(10,len(names)))
    rows=[]
    for group,idx in sets.items():
        for lam in [None,.03,.15]:
            w=np.ones((len(idx),4))/len(idx) if lam is None else fit(G[2],idx,lam)
            s,r=evaluate(G[1],idx,w)
            rows.append(dict(group=group,method='uniforme' if lam is None else f'convexo_{lam}',lam=lam,selection_f1=s,**dict(zip(['RH_f1','T_f1','U_f1','V_f1'],r))))
    rows.sort(key=lambda r:r['selection_f1'],reverse=True); winner=rows[0]; idx=sets[winner['group']]; lam=winner['lam']
    pooled=(G[1]*counts[1]+G[2]*counts[2])/(counts[1]+counts[2]); w=np.ones((len(idx),4))/len(idx) if lam is None else fit(pooled,idx,lam)
    G[0],counts[0]=gram(names,0,t,Y)
    s,r=evaluate(G[0],idx,w); print(pd.DataFrame(rows).drop(columns='lam').to_string(index=False)); print('\nElegido SOLO con f2 -> f1:',winner['group'],winner['method']);print('Fold 0 exploratorio:',s,'RMSE',r)
    uni=np.ones((6,4))/6;print('Core6 uniforme fold0:',evaluate(G[0],sets['core6'],uni)[0]);print('Pesos:\n',pd.DataFrame(w,index=[names[i] for i in idx],columns=['RH','T','U','V']))
    pd.DataFrame(rows).drop(columns='lam').to_csv(RUNS/'diagnostico_ensamble.csv',index=False)
    # Gram-derived normalized inner product of residuals (not centered Pearson correlation).
    for j,var in enumerate(['RH','T','U','V']):
        g=pooled[j]; d=np.sqrt(np.maximum(np.diag(g),1e-12)); pd.DataFrame(g/d[:,None]/d[None,:],index=names,columns=names).to_csv(RUNS/f'diagnostico_similitud_{var}.csv')
    if a.export:
        dest=RUNS/'diagnostico_weights.json'; dest.write_text(json.dumps({'full_'+names[i]:w[k].tolist() for k,i in enumerate(idx) if np.any(w[k]>0)},indent=2)); print('Pesos guardados:',dest)
    print('No es validación ciega: ya se han consultado métricas de fold 0. No ajustar repetidamente por ese fold.')
if __name__=='__main__':main()
