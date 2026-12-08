"""Corrección conservadora por variable, entrenada sobre predicciones OOF de base fija.
Reutiliza características R4; selecciona cada alpha/modelo en F1, no F0.
"""
import argparse,json
import numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits
from corrector_r4 import ROOT,RUNS,VARS,MEMBERS,aggregate,features,sample,fit,predict,apply,load_fold,masks,score,grid,interp,windows

def choose(p,y,t,r):
    # score separable por variable. Una corrección cero siempre está disponible.
    rows=[]
    for alpha in [0.,.05,.1,.15,.2,.25,.35,.5]:
        s=score(apply(p,r,alpha),y,t)
        rows.append(s['rmse'])
    i=np.argmin(rows,axis=0)
    return np.asarray([0.,.05,.1,.15,.2,.25,.35,.5])[i],np.asarray(rows)[i,np.arange(4)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=6);ap.add_argument('--samples',type=int,default=350000);a=ap.parse_args();torch.set_num_threads(min(a.threads,4))
    out=RUNS/'corrector_r5';out.mkdir(exist_ok=True);(out/'DONE').unlink(missing_ok=True)
    tr=np.load(ROOT/'data/train.npz');X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str);st=dict(np.load(ROOT/'data/static.npz')); G=grid(st); W=windows(X,t,[-3,3],True)
    def fold(f):
        pp=[load_fold(n,f,t)[0] for n in MEMBERS];_,v,_,_=masks(t,f);p,s=aggregate(pp);ff=features(p,s,X[v],t[v],st)
        I=interp(X[v],G); ini=interp(W[v,2],G); trend=interp(W[v,1]-W[v,0],G);ff[0][...,16:20]=(I-ini).reshape(-1,2450,4);ff[0][...,20:24]=trend.reshape(-1,2450,4)
        return p,Y[v],t[v],ff
    with threadpool_limits(limits=a.threads):
        p,y,tt,F=fold(2);M2,R2=sample(F,p,y,tt,a.samples,12);del p,y,tt,F
        p,y,tt,F=fold(1);M1,R1=sample(F,p,y,tt,a.samples,13);base=np.array(score(p,y,tt)['rmse']);best=[dict(leaves=7,trees=100,alpha=0.,rmse=float(v)) for v in base];rows=[]
        for leaves,trees in [(7,100),(15,200),(31,350)]:
            bs=fit(M2,R2,a.threads,leaves,trees);r=predict(bs,F,p,a.threads);aa,rr=choose(p,y,tt,r)
            for j in range(4):
                q=dict(variable=VARS[j],leaves=leaves,trees=trees,alpha=float(aa[j]),rmse=float(rr[j]));rows.append(q)
                if rr[j]<best[j]['rmse']:best[j]={k:v for k,v in q.items() if k!='variable'}
            print('F1',rows[-4:],flush=True);del bs,r
        pd.DataFrame(rows).to_csv(out/'candidates.csv',index=False);del p,y,tt,F
        M=np.concatenate([M2,M1]);R=np.concatenate([R2,R1]);del M2,R2,M1,R1
        # fit() trains four variables. Keep only the variable-specific winning model.
        final=[None]*4
        for leaves,trees in sorted({(q['leaves'],q['trees']) for q in best}):
            bs=fit(M,R,a.threads,leaves,trees)
            for j,q in enumerate(best):
                if (q['leaves'],q['trees'])==(leaves,trees):final[j]=bs[j]
            del bs
        del M,R
        alpha=np.array([q['alpha'] for q in best],np.float32)
        for j,b in enumerate(final):b.save_model(str(out/f'residual_{j}.txt'))
        p,y,tt,F=fold(0);c=apply(p,predict(final,F,p,a.threads),alpha);report=[dict(candidate='fixed_base',**score(p,y,tt)),dict(candidate='corrected',**score(c,y,tt))];np.save(out/'val_pred.npy',c);np.save(out/'val_times.npy',tt);pd.DataFrame(report).to_csv(out/'report.csv',index=False);print('F0',report,flush=True);del p,y,tt,F,c,W,X,Y
        te=np.load(ROOT/'data/test.npz');xt,tt=te['X'],te['times'].astype(str);pp=[np.load(RUNS/('full_'+n)/'test_pred.npy',mmap_mode='r') for n in MEMBERS];p,s=aggregate(pp);F=features(p,s,xt,tt,st);c=apply(p,predict(final,F,p,a.threads),alpha);np.save(out/'test_pred.npy',c)
        df=pd.read_csv(ROOT/'data/sample_submission.csv');parts=df.id.str.split('_',expand=True);ti=parts[0].map({k:i for i,k in enumerate(tt)});assert ti.notna().all() and df.id.is_unique and len(df)==646800;df[VARS]=c[ti.to_numpy(),parts[1].astype(int).to_numpy(),parts[2].astype(int).to_numpy()];assert np.isfinite(df[VARS]).all().all();df.to_csv(RUNS/'submission_r5_corrector.csv',index=False,float_format='%.5f')
        (out/'plan.json').write_text(json.dumps(dict(members=MEMBERS,alpha=alpha.tolist(),per_variable=best,protocol='OOF fixed base; F2 fit F1 select F2+F1 refit F0 exploratory'),indent=2));(out/'DONE').write_text('ok');print('Corrector R5 terminado',flush=True)
if __name__=='__main__':main()
