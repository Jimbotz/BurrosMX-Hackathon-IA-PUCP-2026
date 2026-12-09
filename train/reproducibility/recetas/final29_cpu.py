"""FINAL29: limited thermodynamic RH refinement and per-component wind audit.
Place beside final27_cpu.py and final28_cpu.py in final26. No GPU/AWS calls.
Selection uses only labelled historical folds; test only for eligible inference.
"""
from pathlib import Path
import argparse, itertools, json, sys, zipfile
import numpy as np
import pandas as pd
import final27_cpu as a
import final28_cpu as old

FOLDS=(6,2,1,0); RECENT=(1,0)
RH=('keep','vapor_smooth','vapor_pool')
UV=('keep','global60_U','global60_V','focus_U','focus_V','directional','attention_U','attention_V','attention_UV')
HERE=Path(__file__).resolve().parent

def sat(t):
    # Saturation vapour pressure up to a common constant (cancels in RH).
    # Magnus approximation over liquid water, T in Kelvin.
    tc=t-273.15
    a.require(np.isfinite(tc).all() and np.min(tc)>-100 and np.max(tc)<100,'temperature range')
    return np.exp(17.625*tc/(tc+243.04))

def rh_transform(name,p,hist):
    r=p[...,:1]; s=sat(p[...,1:2]); e=r*s
    if name=='keep':return r.copy()
    if name=='vapor_smooth':q=(e+.15*(old.smooth(e,1.)-e))/s
    elif name=='vapor_pool':
        h=[]
        for k in ('ssl_pool','thermo_pool'):
            v=hist[k];h.append(v[...,:1]*sat(v[...,1:2]))
        q=(e+.25*old.smooth((h[0]+h[1])*.5-e,4.))/s
    else:raise ValueError(name)
    return np.clip(q,0,100)

def uv_transform(name,champ,raw,focus,high,hist,dem):
    x=champ[...,2:].copy()
    if name=='keep':return x
    if name=='directional':
        # Independent fixed directional smoothing; no fitted coefficients.
        ns=old.uv_transform('anisotropic_ns',champ,raw,focus,high,hist,dem)
        ew=old.uv_transform('anisotropic_ew',champ,raw,focus,high,hist,dem)
        x[...,0]=ew[...,0];x[...,1]=ns[...,1];return x
    mode,ch=name.split('_');src={'global60':'global60','focus':'focus_lowpass','attention':'attention_lowpass_10'}[mode]
    q=old.uv_transform(src,champ,raw,focus,high,hist,dem)
    if ch=='UV':return q
    j={'U':0,'V':1}[ch];x[...,j]=q[...,j];return x

def selftest():
    rng=np.random.default_rng(29);p=rng.normal(size=(6,7,5,4));p[...,0]+=50;p[...,1]+=280
    h={'thermo_pool':p[...,:2]+.2,'ssl_pool':p+.1,'attention_pool':p+.1,'temp_pool':p[...,1:2]+.1}
    x=old.final27(p,h);d=np.zeros((7,5));t=np.array(['2024060100','2024060103','2024060106','2024060200','2024060203','2024060206'])
    for r in RH:
        q=rh_transform(r,x,h);a.require(q.shape==x[...,:1].shape and np.isfinite(q).all() and q.min()>=0 and q.max()<=100,'RH')
    for u in UV:
        q=uv_transform(u,x,p,p[...,2:]+.2,p[...,2:]-.2,h,d);a.require(q.shape==x[...,2:].shape and np.isfinite(q).all(),'UV')
        if u.endswith('_U'):a.require(np.array_equal(q[...,1],x[...,3]),'V altered')
        if u.endswith('_V'):a.require(np.array_equal(q[...,0],x[...,2]),'U altered')
    for r,u in itertools.product(RH,UV):
        q=x.copy();q[...,:1]=rh_transform(r,x,h);q[...,2:]=uv_transform(u,x,p,p[...,2:]+.2,p[...,2:]-.2,h,d)
        b,n=a.daily_ss(x,p,t);v,_=a.daily_ss(q,p,t)
        a.require(abs(a.delta_from_ss(b,v,n,list(range(4)))-(a.score(q,p)-a.score(x,p)))<1e-12,'metric')
    print('SELFTEST OK',len(RH)*len(UV),'combinations')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ml',type=Path);ap.add_argument('--aws',type=Path);ap.add_argument('--selftest',action='store_true');args=ap.parse_args()
    if args.selftest:selftest();return
    a.require(args.ml and args.aws,'--ml and --aws required');root=args.ml.resolve();h=root/'night24';sys.path.insert(0,str(h));import night24_common as c;import stack25_cpu as s
    a.require(c.H==h,'module path mismatch');out=root/'FINAL29_audit';out.mkdir(exist_ok=True)
    cp=root/'STACK25_audit/submission_stack25_01.csv';fp=root/'FINAL27_audit/submission_final27.csv'
    a.require(a.sha(cp)==a.CHAMP_SHA and a.sha(fp)==old.FINAL_SHA,'champion hash mismatch')
    meta=json.loads((HERE/'history26.json').read_text());hp=HERE/'history26_validation.npz';hf=HERE/'history26_full.npz'
    for path in (hp,hf):a.require(a.sha(path)==meta['sha256'][path.name],'history hash '+path.name)
    for fn,digest in c.M['refs'].items():a.require(a.sha(h/fn)==digest,'ref hash '+fn)
    cv=c.preflight(root/'data');dem=np.load(root/'data/static.npz',allow_pickle=False)['dem'].astype(float)
    a.require(dem.shape==(70,35) and np.isfinite(dem).all(),'DEM')
    rows=pd.read_csv(root/'NIGHT24_audit/all_runs.csv',dtype={'fold':str,'name':str,'compact_sha256':str});a.require(rows.name.is_unique,'duplicate run names');rr=rows.set_index('name').to_dict('index');cache=args.aws.resolve()/'night24/predictions'/s.CAMPAIGN
    def family(f,t):
        result=[]
        for lane,g in s.FAMILIES:
            pp=[]
            for seed in (0,1):
                n=f'night24_{lane}_{g}_s{seed}_f{f}';a.require(n in rr and rr[n]['status']=='ok','missing run '+n)
                path=(h/'train/runs'/n if lane=='local' else cache/lane/n)/'compact.npz';a.require(a.sha(path)==rr[n]['compact_sha256'],'compact hash '+n)
                with np.load(path,allow_pickle=False) as z:
                    a.require(np.array_equal(z['times'].astype(str),t),'times '+n);v=z['uv'].astype(float)
                a.require(v.shape==(len(t),70,35,2) and np.isfinite(v).all(),'shape '+n);pp.append(v)
            result.append((pp[0]+pp[1])*.5)
        return result
    fw=s.recipe(.45,['uv128_ridge','uv192_oro_ridge','uv192_convnext'],focus_fraction=.5);gw=s.recipe(.60)
    bss={};counts={};daily={};base_scores={};audit={}
    with np.load(hp,allow_pickle=False) as hz:
        for f in FOLDS:
            ts,ev,y,b,bs=cv[f];t=ts[ev];y=y.astype(float);b=b.astype(float)
            with np.load(h/('fusion12_ref.npz' if f in RECENT else 'proxy_oof.npz'),allow_pickle=False) as z:
                a.require(np.array_equal(z[f't{f}'].astype(str),t),'reference times');ref=z[f'p{f}'].astype(float)
            hist={}
            if f in RECENT:
                a.require(np.array_equal(hz[f't{f}'].astype(str),t),'history times');hist={g:hz[f'{g}_{f}'].astype(float) for g in meta['groups']}
            ruv=ref[...,2:];preds=[ruv,ruv+(b[...,2:]-ruv)/.30]+family(f,t)
            raw=b.copy();raw[...,2:]=s.combine(preds,s.recipe(.50));night=b.copy();night[...,2:]=s.combine(preds,s.PRIOR)
            a.require(abs(a.score(raw,y)-a.score(night,y)-a.EXPECTED[f])<2e-6,'STACK25 reproduction')
            champ=old.final27(raw,hist);d=a.score(champ,y)-a.score(raw,y);a.require(abs(d-old.EXPECTED_FINAL[f])<2e-6,'FINAL27 reproduction')
            base_scores[str(f)]=a.score(champ,y);print('FINAL27 VERIFIED',f,base_scores[str(f)],flush=True)
            bss[f],counts[f]=a.daily_ss(champ,y,t);daily[f]={};audit[str(f)]={}
            focus=s.combine(preds,fw);high=s.combine(preds,gw)
            if f in RECENT:
                for name in RH:
                    q=rh_transform(name,champ,hist);v,_=a.daily_ss(q,y[...,:1],t);daily[f]['rh_'+name]=v
                    audit[str(f)]['rh_'+name]=a.delta_from_ss(bss[f][:,:1],v,counts[f],[0])
            for name in UV:
                if f not in RECENT and name.startswith('attention'):continue
                q=uv_transform(name,champ,raw,focus,high,hist,dem);v,_=a.daily_ss(q,y[...,2:],t);daily[f]['uv_'+name]=v
                audit[str(f)]['uv_'+name]={str(j):a.delta_from_ss(bss[f][:,j:j+1],v[:,j-2:j-1],counts[f],[j]) for j in (2,3)}
    records=[]
    for r,u in itertools.product(RH,UV):
        ds={};ci={};half={};proxy={}
        for f in RECENT:
            q=bss[f].copy();q[:,:1]=daily[f]['rh_'+r];q[:,2:]=daily[f]['uv_'+u];n=counts[f]
            ds[str(f)]=a.delta_from_ss(bss[f],q,n,list(range(4)));ci[str(f)]=a.bootstrap(bss[f],q,n,list(range(4)),f)
            for j,ix in enumerate(np.array_split(np.arange(len(n)),2)):
                half[f'{f}_{j}']=a.delta_from_ss(bss[f][ix],q[ix],n[ix],list(range(4)))
        for f in (6,2):
            if 'uv_'+u in daily[f]:proxy[str(f)]=a.delta_from_ss(bss[f][:,2:],daily[f]['uv_'+u],counts[f],[2,3])
        mean=float(np.mean(list(ds.values())));worst=min(ds.values())
        eligible=mean>=.00050 and worst>=.00020 and min(v[0] for v in ci.values())>0 and min(half.values())>=-.00010 and len(proxy)==2 and min(proxy.values())>=-1e-10
        records.append(dict(rh=r,uv=u,delta_recent=ds,ci=ci,half=half,uv_proxy=proxy,mean_recent=mean,worst_recent=worst,eligible=bool(eligible)))
    records.sort(key=lambda r:(r['eligible'],r['mean_recent']+.5*r['worst_recent']),reverse=True);chosen=next((r for r in records if r['eligible']),None)
    c.atomic(out/'rankings.json',records);c.atomic(out/'component_audit.json',audit)
    pd.DataFrame([{k:r[k] for k in ('rh','uv','mean_recent','worst_recent','eligible')}|{f'F{f}':r['delta_recent'].get(str(f),r['uv_proxy'].get(str(f))) for f in FOLDS} for r in records]).to_csv(out/'scores.csv',index=False)
    print(pd.read_csv(out/'scores.csv').to_string(index=False),flush=True);print('BEST',records[0],flush=True)
    manifest=dict(champion_sha256=old.FINAL_SHA,selected=chosen,base_scores=base_scores,gate=dict(mean_recent=.00050,worst_recent=.00020,p10_positive=True,half_min=-.00010,proxy_nonnegative=True),limitations='F0/F1 reused; humidity pilot selected from FUSION12 June diagnostics; May only wind proxy; attention lacks May; no independent holdout. No test fitting, AWS requests, or automatic upload.')
    if chosen:
        # Only after selection, use test timestamps and already-frozen predictions.
        with np.load(root/'data/test.npz',allow_pickle=False) as z:t=z['times'].astype(str);t=t[np.array([int(v[-2:])%3==0 for v in t])]
        ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in t for i in range(70) for j in range(35)]);a.require(len(ids)==646800,'test row count')
        sample=root/'data/sample_submission.csv';a.require(a.sha(sample)==c.M['data']['sample_submission.csv'],'sample hash')
        frames=[pd.read_csv(v,dtype={'id':str}) for v in (fp,cp,sample)]
        for df in frames:a.require(list(df)==['id','RH','T','U','V'] and np.array_equal(df.id.to_numpy(),ids),'CSV alignment')
        champ,raw=[df[['RH','T','U','V']].to_numpy(dtype=float).reshape(len(t),70,35,4) for df in frames[:2]]
        # FUSION12 and FULL20 only needed for the same recipes as validation.
        bp=root/'FULL20_candidates/submission_full20_rh30_uv30.csv';a.require(a.sha(bp)==s.BASE_SHA,'FULL20 hash');rf=root/'full20/fusion12_frozen.csv'
        if not rf.is_file():
            found=list((root/'full20').rglob('fusion12_frozen.csv'));a.require(len(found)==1,'missing frozen FUSION12');rf=found[0]
        fm=json.loads((root/'FULL20_candidates/FULL20_manifest.json').read_text());digest=next((fm[k] for k in ('base_sha256','fusion12_sha256','champion_sha256') if k in fm),None);a.require(digest and a.sha(rf)==digest,'FUSION12 hash')
        fds=[pd.read_csv(v,dtype={'id':str}) for v in (rf,bp)]
        for df in fds:a.require(list(df)==['id','RH','T','U','V'] and np.array_equal(df.id.to_numpy(),ids),'source alignment')
        ref,b=[df[['U','V']].to_numpy(dtype=float).reshape(len(t),70,35,2) for df in fds]
        preds=[ref,ref+(b-ref)/.30]+family('full',t);a.require(np.max(np.abs(s.combine(preds,s.recipe(.50))-raw[...,2:]))<2e-7,'GLOBAL50 full reproduction')
        focus=s.combine(preds,fw);high=s.combine(preds,gw)
        with np.load(hf,allow_pickle=False) as z:
            a.require(np.array_equal(z['tfull'].astype(str),t),'history full times');hist={g:z[f'{g}_full'].astype(float) for g in meta['groups']}
        a.require(np.max(np.abs(old.final27(raw,hist)-champ))<2e-7,'FINAL27 full reproduction')
        q=champ.copy();q[...,:1]=rh_transform(chosen['rh'],champ,hist);q[...,2:]=uv_transform(chosen['uv'],champ,raw,focus,high,hist,dem)
        a.require(np.isfinite(q).all() and np.array_equal(q[...,1],champ[...,1]),'output values')
        df=frames[0].copy();df[['RH','T','U','V']]=q.reshape(-1,4);dst=out/'submission_final29.csv';tmp=dst.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');tmp.replace(dst)
        check=pd.read_csv(dst,dtype={'id':str});a.require(np.array_equal(check.id.to_numpy(),ids) and np.max(np.abs(check[['RH','T','U','V']].to_numpy()-q.reshape(-1,4)))<1e-7,'output check');manifest.update(file=dst.name,sha256=a.sha(dst));print('BUILT',dst,flush=True)
    else:print('NO CANDIDATE PASSED. SAVE SUBMISSIONS.',flush=True)
    c.atomic(out/'manifest.json',manifest)
    with zipfile.ZipFile(out/'FINAL29_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for fn in ('manifest.json','rankings.json','scores.csv','component_audit.json'):z.write(out/fn,fn)
    print('REPORT',out/'FINAL29_REPORT.zip',flush=True)

if __name__=='__main__':main()
