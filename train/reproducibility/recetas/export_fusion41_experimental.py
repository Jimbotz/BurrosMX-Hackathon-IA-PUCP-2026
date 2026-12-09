"""FUSION41: fixed component-wise blends from NIGHT38/39. No training/network/upload."""
import argparse, os, sys, json, zipfile
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='4'
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
# First candidate is exactly additive from AUDIT40 scores; other two test cross-model covariance.
RECIPES={'split':(0.10,0.05,0.,False), 'split_local':(0.10,0.05,0.05,False), 'split_local_hp':(0.10,0.05,0.05,True)}
GATE={'mean_recent':.0005,'worst_recent':.0002,'p10_positive':True,'half_min':-.0001,'may_nonnegative':True}
EXPECTED={0:0.00022341899906715907,1:0.00044088162024465055}
# Values for the control are calculated directly from the supplied scores.csv (see manifest).
FOLDS=(6,2,1,0)
HYBRID='dd8998f43d8c91da9e8f4618d8bcb97e31771cf5e0c324d605c3cb647a0caf9c'
def require(c,m):
    if not c: raise RuntimeError(m)
def blend(b,oro,flat,local,recipe):
    u,v,l,hp=recipe; q=b.copy(); d=local[...,2]-b[...,2]
    if hp: d=d-gaussian_filter(d,sigma=(0,2,2),mode='nearest')
    q[...,2]=b[...,2]+u*(oro[...,2]-b[...,2])+l*d
    q[...,3]=b[...,3]+v*(flat[...,3]-b[...,3]); return q

def selftest():
    rng=np.random.default_rng(41); b=rng.normal(size=(3,70,35,4)); o=b+1; f=b-2; l=b+3
    q=blend(b,o,f,l,RECIPES['split']);require(np.array_equal(q[...,:2],b[...,:2]),'RH/T');require(np.allclose(q[...,2],b[...,2]+.1) and np.allclose(q[...,3],b[...,3]-.1),'split')
    q=blend(b,o,f,l,RECIPES['split_local']);require(np.allclose(q[...,2],b[...,2]+.25),'direct local')
    q=blend(b,o,f,l,RECIPES['split_local_hp']);require(np.allclose(q[...,2],b[...,2]+.1),'high pass constant');print('SELFTEST OK: split, channel preservation, direct and high-pass residuals')

def main(a):
    root=a.ml.resolve()
    for h in (root/'final26',root/'night38',root/'night39'): sys.path.insert(0,str(h))
    import audit33_cpu as audit
    import reference39,train38,train39,run38,run39,collect39
    require(train39.sha(a.champion)==HYBRID,'champion hash mismatch')
    dirs={n:Path(json.loads((root/f'night{n}'/'latest_launch.json').read_text())['run_dir']) for n in (38,39)}
    def get(n,name,f,tt):
        tr,ru=(train38,run38) if n==38 else (train39,run39)
        lane=tr.CONFIGS[name]['lane']; base=dirs[n]/'local' if lane=='local' else dirs[n]/'cloud'/lane
        d=base/f'{name}_{f}';require(ru.valid(d,name,str(f)),f'invalid run {d}')
        m=json.loads((d/'manifest.json').read_text());require(f=='full' or (m['cutoff']==tr.cutoff(tr.FOLDS[int(f)][0]) and m['train_last']<m['cutoff']),f'future labels {d}')
        return collect39.compact(d,f,tt)
    def preds(f,tt):
        o=(get(39,'oro192_ridge',f,tt)+get(39,'oro192_ridge_rep1',f,tt))/2
        fl=(get(39,'flat192_long',f,tt)+get(39,'flat192_long_rep1',f,tt))/2
        return o,fl,get(38,'local_seed',f,tt)
    out=root/'FUSION41_experimental';out.mkdir(exist_ok=True); refs=reference39.reconstruct(root,a.aws);rows=[];ranking=[]
    # Recompute the known split score independently, from predictions and historical labels.
    controls=pd.read_csv(dirs[39]/'audit/scores.csv')
    expected={}
    for f in FOLDS:
        def val(g,w,c):
            z=controls[(controls.group==g)&(controls['mode']=='UV')&(controls.alpha==w)&(controls.fold==f)];require(len(z)==1,'missing report control');return float(z['delta_'+c].iloc[0])
        expected[f]=val('oro192_ridge_seedpool',.1,'U')+val('flat192_long_seedpool',.05,'V')
    for f,(tt,b,y,tag) in refs.items():
        o,fl,l=preds(f,tt)
        for name,r in RECIPES.items():
            q=blend(b,o,fl,l,r); d=float(audit.score(q,y)-audit.score(b,y));require(np.isfinite(q).all() and np.array_equal(q[...,:2],b[...,:2]),'channel contract')
            if name=='split':require(abs(d-expected[f])<2e-7,f'control mismatch {f}: {d} vs {expected[f]}')
            ci=audit.block_bootstrap(b,q,y,tt);ss,n=audit.a.daily_ss(b,y,tt);qs,_=audit.a.daily_ss(q,y,tt); halves=[float(audit.a.delta_from_ss(ss[ix],qs[ix],n[ix],list(range(4)))) for ix in np.array_split(np.arange(len(n)),2)]
            per=audit.change(b,q,y); row=dict(recipe=name,fold=f,reference=tag,delta=d,p10=ci[0],half_first=halves[0],half_last=halves[1],delta_U=float(per[2]),delta_V=float(per[3]));rows.append(row);print('FUSION41',json.dumps(row),flush=True)
    for name,r in RECIPES.items():
        z={v['fold']:v for v in rows if v['recipe']==name};j=[z[f] for f in (1,0)];mean=float(np.mean([v['delta'] for v in j]));worst=min(v['delta'] for v in j);p10=min(v['p10'] for v in j);half=min(min(v['half_first'],v['half_last']) for v in j);may=min(z[f]['delta'] for f in (6,2));ok=mean>=GATE['mean_recent'] and worst>=GATE['worst_recent'] and p10>0 and half>=GATE['half_min'] and may>=0
        ranking.append(dict(recipe=name,mean_recent=mean,worst_recent=worst,p10_min=p10,half_min=half,may_min=may,eligible=bool(ok)))
    ranking.sort(key=lambda v:(v['eligible'],v['mean_recent']),reverse=True);best=next((v for v in ranking if v['eligible']),None)
    manifest=dict(selected=best,gate=GATE,recipes=RECIPES,control=expected,limitations='Report-informed exploratory recipes, reused folds, no independent holdout. May wind proxies. No test fitting or upload. RH/T untouched.')
    # Fixed exploratory export: keep the original gate and do not mark this candidate eligible.
    experimental=next(v for v in ranking if v['recipe']=='split_local')
    require(best is None, 'Unexpected change: original gate now passes; inspect report before exporting')
    require(not experimental['eligible'] and 0.0004<=experimental['mean_recent']<GATE['mean_recent'] and experimental['worst_recent']>=GATE['worst_recent'] and experimental['p10_min']>0 and experimental['half_min']>=GATE['half_min'] and experimental['may_min']>=0,'Exploratory export blocked: expected historical stability not reproduced')
    require(abs(experimental['mean_recent']-0.00043900398453294853)<2e-7,'Split Local result mismatch')
    manifest.update(experimental_export=experimental, status='EXPLORATORY_NOT_GATE_APPROVED', decision='Fixed Split Local recipe only; not automatically selected or uploaded.')
    if experimental:
        sm=root/'data/sample_submission.csv';require(train39.sha(sm)==train39.HASH['sample_submission.csv'],'sample hash');df=pd.read_csv(a.champion,dtype={'id':str});sample=pd.read_csv(sm,dtype={'id':str});require(list(df)==['id','RH','T','U','V'] and list(sample)==list(df) and np.array_equal(df.id,sample.id),'IDs mismatch');tt=np.unique(df.id.str.slice(0,10));ids=np.array([f'{t}_{i:02d}_{j:02d}' for t in tt for i in range(70) for j in range(35)]);require(len(ids)==646800 and np.array_equal(ids,df.id.to_numpy()),'IDs order');b=df[['RH','T','U','V']].to_numpy().reshape(len(tt),70,35,4);q=blend(b,*preds('full',tt),RECIPES[experimental['recipe']]);require(np.isfinite(q).all(),'finite FULL');df[['U','V']]=q[...,2:].reshape(-1,2);dst=out/'submission_fusion41_experimental.csv';tmp=dst.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');ck=pd.read_csv(tmp,dtype={'id':str});require(np.array_equal(ck.id,sample.id) and np.max(np.abs(ck[['RH','T','U','V']].to_numpy()-q.reshape(-1,4)))<1e-7,'CSV verification');tmp.replace(dst);manifest.update(file=dst.name,sha256=train39.sha(dst));print('EXPLORATORY CSV BUILT; ORIGINAL GATE NOT PASSED',dst)
    else: print('NO CANDIDATE PASSED. KEEP HYBRID32.')
    pd.DataFrame(rows).to_csv(out/'scores.csv',index=False);(out/'rankings.json').write_text(json.dumps(ranking,indent=2));(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('FUSION41 RESULT',json.dumps(ranking),flush=True)
    with zipfile.ZipFile(out/'FUSION41_EXPERIMENTAL_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for k in ('scores.csv','rankings.json','manifest.json'):z.write(out/k,k)
    print('REPORT',out/'FUSION41_EXPERIMENTAL_REPORT.zip',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');p.add_argument('--export-experimental',action='store_true');p.add_argument('--ml',type=Path);p.add_argument('--aws',type=Path);p.add_argument('--champion',type=Path);a=p.parse_args();
    if a.selftest: selftest()
    elif a.export_experimental: main(a)
    else: p.error('Explicit --export-experimental required; original gate remains unchanged')
