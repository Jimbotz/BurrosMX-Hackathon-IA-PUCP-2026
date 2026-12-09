"""ANALOG30: same-UTC-hour wind kernel ridge on labelled historical GFS/WRF.
Run beside final29_cpu.py. CPU only; no AWS network, no test fitting, no upload.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='4'
from pathlib import Path
from datetime import datetime,timedelta
import argparse, json, sys, zipfile
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import final27_cpu as a
import final28_cpu as old
import final29_cpu as v29

FOLDS=(6,2,1,0);RECENT=(1,0);HERE=Path(__file__).resolve().parent
BASE={6:.484289574375681,2:.5311122479458987,1:.5197966870550507,0:.5099265809563832}
# Fixed pilot-informed alternatives; no weights fitted on June or test.
RECIPES=[('keep',0.,0.),('U05',.05,0.),('U10',.10,0.),('UV05',.05,.05),('UV10',.10,.10),('U10V05',.10,.05),('V05',0.,.05)]

def hours(t):return np.array([int(v[-2:]) for v in t])
def indices(all_t,t):
    i=np.searchsorted(all_t,t);a.require(np.all(i<len(all_t)) and np.array_equal(all_t[i],t),'timestamp alignment');return i

def analog(X,Y,t,xq,tq,cutoff):
    """Only training rows strictly before cutoff; separate model per evaluated UTC hour."""
    th=hours(t);qh=hours(tq);tr=np.where((t<cutoff)&(th%3==0))[0]
    a.require(len(tr)>0 and np.all(t[tr]<cutoff),'training cutoff')
    # Wind-only kernel across the complete coarse GFS map; training-only scaling.
    xx=X[...,2:].astype(float);zz=xq[...,2:].astype(float)
    mu=xx[tr].mean((0,1,2));sd=np.maximum(xx[tr].std((0,1,2)),1e-8)
    xx=((xx-mu)/sd).reshape(len(t),-1);zz=((zz-mu)/sd).reshape(len(tq),-1)
    out=np.empty((len(tq),*Y.shape[1:3],2),float)
    for h in np.unique(qh):
        it=tr[th[tr]==h];iv=np.where(qh==h)[0];a.require(len(it)>=10,f'insufficient same-hour rows {h}')
        z=xx[it];q=zz[iv];d=z.shape[1]
        k=np.exp(-cdist(z,z,'sqeuclidean')/(.7*d))+.3*(z@z.T)/d
        kq=np.exp(-cdist(q,z,'sqeuclidean')/(.7*d))+.3*(q@z.T)/d
        target=Y[it,...,2:].reshape(len(it),-1).astype(float);m=target.mean(0)
        coef=solve(k+.20*np.eye(len(it)),target-m,assume_a='pos')
        out[iv]=(kq@coef+m).reshape(len(iv),*Y.shape[1:3],2)
    a.require(np.isfinite(out).all(),'nonfinite analog prediction')
    return out,dict(cutoff=cutoff,train_rows=int(len(tr)),train_last=str(t[tr[-1]]))

def transform(p,uv,rh,wu,wv):
    q=p.copy()
    if rh=='vapor':q[...,:1]=v29.rh_transform('vapor_smooth',p,{})
    w=np.array([wu,wv]);q[...,2:]=p[...,2:]+w*(uv-p[...,2:])
    return q

def selftest():
    rng=np.random.default_rng(30);t=np.array([f'202405{d:02d}00' for d in range(1,21)]);X=rng.normal(size=(20,4,3,4));Y=rng.normal(size=(20,7,5,4));Y[...,0]+=50;Y[...,1]+=280
    p,info=analog(X,Y,t,X[-2:],t[-2:],'2024051800');a.require(p.shape==(2,7,5,2) and info['train_rows']==17,'analog shape/cutoff')
    Y2=Y.copy();Y2[17:]+=10000;q,_=analog(X,Y2,t,X[-2:],t[-2:],'2024051800');a.require(np.array_equal(p,q),'future-label leakage')
    for rh in ('keep','vapor'):
        for _,u,v in RECIPES:
            z=transform(Y[-2:],p,rh,u,v);a.require(np.array_equal(z[...,1],Y[-2:,...,1]),'temperature changed');a.require(np.isfinite(z).all(),'nonfinite transform')
    print('SELFTEST OK',2*len(RECIPES),'recipes; future labels excluded',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ml',type=Path);ap.add_argument('--aws',type=Path);ap.add_argument('--selftest',action='store_true');args=ap.parse_args()
    if args.selftest:selftest();return
    a.require(args.ml and args.aws,'--ml and --aws required');root=args.ml.resolve();h=root/'night24';sys.path.insert(0,str(h));import night24_common as c;import stack25_cpu as s
    a.require(c.H==h,'module path mismatch');out=root/'ANALOG30_audit';out.mkdir(exist_ok=True)
    cp=root/'STACK25_audit/submission_stack25_01.csv';fp=root/'FINAL27_audit/submission_final27.csv'
    a.require(a.sha(cp)==a.CHAMP_SHA and a.sha(fp)==old.FINAL_SHA,'champion hash mismatch')
    meta=json.loads((HERE/'history26.json').read_text());hp=HERE/'history26_validation.npz';a.require(a.sha(hp)==meta['sha256'][hp.name],'history hash')
    for fn,digest in c.M['refs'].items():a.require(a.sha(h/fn)==digest,'reference hash '+fn)
    cv=c.preflight(root/'data')
    with np.load(root/'data/train.npz',allow_pickle=False) as z:X=z['X'];Y=z['Y'];t=z['times'].astype(str)
    a.require(np.all(t[:-1]<t[1:]),'training times not sorted unique')
    rows=pd.read_csv(root/'NIGHT24_audit/all_runs.csv',dtype={'fold':str,'name':str,'compact_sha256':str});a.require(rows.name.is_unique,'duplicate run names');rr=rows.set_index('name').to_dict('index');cache=args.aws.resolve()/'night24/predictions'/s.CAMPAIGN
    def family(f,ts):
        result=[]
        for lane,g in s.FAMILIES:
            pp=[]
            for seed in (0,1):
                n=f'night24_{lane}_{g}_s{seed}_f{f}';a.require(n in rr and rr[n]['status']=='ok','missing run '+n)
                path=(h/'train/runs'/n if lane=='local' else cache/lane/n)/'compact.npz';a.require(a.sha(path)==rr[n]['compact_sha256'],'compact hash '+n)
                with np.load(path,allow_pickle=False) as z:a.require(np.array_equal(z['times'].astype(str),ts),'times '+n);v=z['uv'].astype(float)
                a.require(v.shape==(len(ts),70,35,2) and np.isfinite(v).all(),'shape '+n);pp.append(v)
            result.append((pp[0]+pp[1])*.5)
        return result
    bss={};counts={};daily={};fitinfo={};components={};base_scores={}
    with np.load(hp,allow_pickle=False) as hz:
        for f in FOLDS:
            ts,ev,y,b,bs=cv[f];tt=ts[ev];y=y.astype(float);b=b.astype(float);i=indices(t,tt)
            a.require(np.array_equal(Y[i],y),'WRF mismatch')
            with np.load(h/('fusion12_ref.npz' if f in RECENT else 'proxy_oof.npz'),allow_pickle=False) as z:
                a.require(np.array_equal(z[f't{f}'].astype(str),tt),'reference times');ref=z[f'p{f}'].astype(float)
            hist={}
            if f in RECENT:
                a.require(np.array_equal(hz[f't{f}'].astype(str),tt),'history times');hist={g:hz[f'{g}_{f}'].astype(float) for g in meta['groups']}
            ruv=ref[...,2:];preds=[ruv,ruv+(b[...,2:]-ruv)/.30]+family(f,tt)
            raw=b.copy();raw[...,2:]=s.combine(preds,s.recipe(.50));night=b.copy();night[...,2:]=s.combine(preds,s.PRIOR)
            a.require(abs(a.score(raw,y)-a.score(night,y)-a.EXPECTED[f])<2e-6,'STACK25 mismatch')
            champ=old.final27(raw,hist);bs=a.score(champ,y);a.require(abs(bs-BASE[f])<2e-6,'FINAL27 mismatch');base_scores[str(f)]=bs;print('FINAL27 VERIFIED',f,bs,flush=True)
            cutoff=(datetime.strptime(str(tt[0]),'%Y%m%d%H')-timedelta(hours=24)).strftime('%Y%m%d%H')
            uv,fi=analog(X,Y,t,X[i],tt,cutoff);fitinfo[str(f)]=fi;print('ANALOG FIT',f,fi,flush=True)
            bss[f],counts[f]=a.daily_ss(champ,y,tt);daily[f]={};components[str(f)]={}
            for rh in ('keep','vapor'):
                if f not in RECENT and rh!='keep':continue
                for name,u,v in RECIPES:
                    q=transform(champ,uv,rh,u,v);ss,_=a.daily_ss(q,y,tt);daily[f][(rh,name)]=ss
                    components[str(f)][rh+'_'+name]=[a.delta_from_ss(bss[f][:,j:j+1],ss[:,j:j+1],counts[f],[j]) for j in range(4)]
    records=[]
    for rh in ('keep','vapor'):
        for name,u,v in RECIPES:
            ds={};ci={};half={};proxy={}
            for f in RECENT:
                ss=daily[f][(rh,name)];n=counts[f];ds[str(f)]=a.delta_from_ss(bss[f],ss,n,list(range(4)));ci[str(f)]=a.bootstrap(bss[f],ss,n,list(range(4)),f)
                for j,ix in enumerate(np.array_split(np.arange(len(n)),2)):half[f'{f}_{j}']=a.delta_from_ss(bss[f][ix],ss[ix],n[ix],list(range(4)))
            for f in (6,2):proxy[str(f)]=a.delta_from_ss(bss[f][:,2:],daily[f][('keep',name)][:,2:],counts[f],[2,3])
            mean=float(np.mean(list(ds.values())));worst=min(ds.values())
            eligible=mean>=.0005 and worst>=.0002 and min(vv[0] for vv in ci.values())>0 and min(half.values())>=-.0001 and min(proxy.values())>=-1e-10
            records.append(dict(rh=rh,uv=name,weights=[u,v],delta_recent=ds,ci=ci,half=half,uv_proxy=proxy,mean_recent=mean,worst_recent=worst,eligible=bool(eligible)))
    records.sort(key=lambda r:(r['eligible'],r['mean_recent']+.5*r['worst_recent']),reverse=True);chosen=next((r for r in records if r['eligible']),None)
    c.atomic(out/'rankings.json',records);c.atomic(out/'component_audit.json',components)
    pd.DataFrame([{k:r[k] for k in ('rh','uv','mean_recent','worst_recent','eligible')}|{f'F{f}':r['delta_recent'].get(str(f),r['uv_proxy'].get(str(f))) for f in FOLDS} for r in records]).to_csv(out/'scores.csv',index=False)
    print(pd.read_csv(out/'scores.csv').to_string(index=False),flush=True);print('BEST',records[0],flush=True)
    manifest=dict(champion_sha256=old.FINAL_SHA,selected=chosen,base_scores=base_scores,fitinfo=fitinfo,gate=dict(mean_recent=.0005,worst_recent=.0002,p10_positive=True,half_min=-.0001,proxy_nonnegative=True),limitations='Pilot-informed kernel and weights; reused F0/F1, May wind proxy, no independent holdout. No test fitting, AWS requests or automatic upload.')
    if chosen:
        with np.load(root/'data/test.npz',allow_pickle=False) as z:tt=z['times'].astype(str);ev=hours(tt)%3==0;xq=z['X'][ev];tt=tt[ev]
        ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in tt for i in range(70) for j in range(35)]);a.require(len(ids)==646800,'test row count')
        sample=root/'data/sample_submission.csv';a.require(a.sha(sample)==c.M['data']['sample_submission.csv'],'sample hash')
        df=pd.read_csv(fp,dtype={'id':str});sm=pd.read_csv(sample,dtype={'id':str})
        for frame in (df,sm):a.require(list(frame)==['id','RH','T','U','V'] and np.array_equal(frame.id.to_numpy(),ids),'CSV alignment')
        champ=df[['RH','T','U','V']].to_numpy(dtype=float).reshape(len(tt),70,35,4);uv,fi=analog(X,Y,t,xq,tt,str(tt[0]));manifest['full_fit']=fi
        q=transform(champ,uv,chosen['rh'],*chosen['weights']);a.require(np.isfinite(q).all() and np.array_equal(q[...,1],champ[...,1]),'output values')
        df[['RH','T','U','V']]=q.reshape(-1,4);dst=out/'submission_analog30.csv';tmp=dst.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');tmp.replace(dst)
        check=pd.read_csv(dst,dtype={'id':str});a.require(np.array_equal(check.id.to_numpy(),ids) and np.max(np.abs(check[['RH','T','U','V']].to_numpy()-q.reshape(-1,4)))<1e-7,'output check');manifest.update(file=dst.name,sha256=a.sha(dst));print('BUILT',dst,flush=True)
    else:print('NO CANDIDATE PASSED. SAVE SUBMISSIONS.',flush=True)
    c.atomic(out/'manifest.json',manifest)
    with zipfile.ZipFile(out/'ANALOG30_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for fn in ('manifest.json','rankings.json','scores.csv','component_audit.json'):z.write(out/fn,fn)
    print('REPORT',out/'ANALOG30_REPORT.zip',flush=True)

if __name__=='__main__':main()
