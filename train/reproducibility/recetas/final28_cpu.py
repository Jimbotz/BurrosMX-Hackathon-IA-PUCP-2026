"""FINAL28: restricted CPU-only postprocessing of FINAL27. No AWS calls or training.
Place beside final27_cpu.py and history26*. No test features used for selection.
"""
from pathlib import Path
import argparse,json,sys,zipfile,itertools
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import final27_cpu as a

FINAL_SHA='9b51667aec85efc7127b1c2c460b5333cec470ff8c95d77081b961bdac16a3f1'
EXPECTED_FINAL={1:.0009850906229019224,0:.00041718868104675185,6:.0008877267174875764,2:.0005022280280133951}
FOLDS=(6,2,1,0);RECENT=(1,0)
HERE=Path(__file__).resolve().parent
# Fixed candidates. No sweep of continuous parameters, no public scores in selection.
RH=('keep','ssl_residual','thermo_residual','specialist_residual')
UV=('keep','focus_lowpass','global60','terrain_diffusion','anisotropic_ns','anisotropic_ew','attention_lowpass_05','attention_lowpass_10')

def smooth(x,sy,sx=None):
    return gaussian_filter(x,(0,sy,sy if sx is None else sx,0),mode='nearest')

def terrain_diffusion(x,dem):
    # 4-neighbor local diffusion, without wrapping at the borders.
    # Use symmetric conductivity: large height changes inhibit diffusion.
    change=np.zeros_like(x); denom=np.zeros_like(dem,dtype=float)
    for axis in (0,1):
        l=[slice(None)]*2;r=[slice(None)]*2;l[axis]=slice(None,-1);r[axis]=slice(1,None);l=tuple(l);r=tuple(r)
        w=np.exp(-np.abs(dem[l]-dem[r])/500.)
        ll=(slice(None),)+l+(slice(None),);rr=(slice(None),)+r+(slice(None),)
        diff=(x[rr]-x[ll])*w[None,...,None]
        change[ll]+=diff;change[rr]-=diff;denom[l]+=w;denom[r]+=w
    return x+change/np.maximum(denom,1e-9)[None,...,None]

def final27(p,hist):
    q=p.copy();q[...,2:]=p[...,2:]+.15*(smooth(p[...,2:],1)-p[...,2:])
    if 'temp_pool' in hist:q[...,1:2]=p[...,1:2]+.30*smooth(hist['temp_pool']-p[...,1:2],4)
    return q

def rh_transform(name,p,ref,hist):
    x=p[...,:1];
    if name=='keep':return x.copy()
    if name=='specialist_residual':d=(x-ref[...,:1])*.5;w=1.
    else:
        g={'ssl_residual':'ssl_pool','thermo_residual':'thermo_pool'}[name];d=hist[g][...,:1]-x;w=.25
    return np.clip(x+w*smooth(d,4),0,100)

def uv_transform(name,champ,raw,focus,high,hist,dem):
    x=champ[...,2:];v=raw[...,2:]
    if name=='keep':return x.copy()
    if name=='focus_lowpass':return x+smooth(focus-v,1.)
    if name=='global60':return high+.15*(smooth(high,1)-high)
    if name=='terrain_diffusion':
        # Substitute the original isotropic filter by terrain-aware diffusion;
        # 3 repeated steps broaden the local kernel; not a second full smooth.
        d=v
        for _ in range(3):d=terrain_diffusion(d,dem)
        return v+.20*(d-v)
    if name=='anisotropic_ns':return v+.15*(smooth(v,1.5,.5)-v)
    if name=='anisotropic_ew':return v+.15*(smooth(v,.5,1.5)-v)
    if name.startswith('attention_lowpass'):
        w=.05 if name.endswith('05') else .10
        return x+w*smooth(hist['attention_pool'][...,2:]-x,2.)
    raise ValueError(name)

def require(ok,msg):a.require(ok,msg)

def assess(b,q,n,cs,f):
    return a.delta_from_ss(b,q,n,cs),a.bootstrap(b,q,n,cs,f)

def selftest():
    rng=np.random.default_rng(28);p=rng.normal(size=(8,7,5,4));p[...,0]+=50;p[...,1]+=280;d=rng.uniform(0,5000,(7,5));hist={'temp_pool':p[...,1:2]+.3,'ssl_pool':p+.2,'thermo_pool':p+.1,'attention_pool':p-.2};q=final27(p,hist);ref=p-.1;focus=p[...,2:]+.1;high=p[...,2:]-.2
    require(np.allclose(terrain_diffusion(np.ones((8,7,5,2)),d),1),'constant field changed')
    for name in RH:require(rh_transform(name,q,ref,hist).shape==q[...,:1].shape,'RH shape')
    for name in UV:require(np.isfinite(uv_transform(name,q,p,focus,high,hist,d)).all(),'UV finite')
    print('SELFTEST OK',len(RH)*len(UV),'fixed combinations')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ml',type=Path);ap.add_argument('--aws',type=Path);ap.add_argument('--selftest',action='store_true');args=ap.parse_args()
    if args.selftest:selftest();return
    require(args.ml and args.aws,'--ml and --aws required');root=args.ml.resolve();h=root/'night24';sys.path.insert(0,str(h));import night24_common as c;import stack25_cpu as s
    require(c.H==h,'module mismatch');out=root/'FINAL28_audit';out.mkdir(exist_ok=True)
    cp=root/'STACK25_audit/submission_stack25_01.csv';fp=root/'FINAL27_audit/submission_final27.csv';require(a.sha(cp)==a.CHAMP_SHA and a.sha(fp)==FINAL_SHA,'champion hash mismatch')
    meta=json.loads((HERE/'history26.json').read_text());require(a.sha(HERE/'history26_validation.npz')==meta['sha256']['history26_validation.npz'],'history validation hash');require(a.sha(HERE/'history26_full.npz')==meta['sha256']['history26_full.npz'],'history full hash')
    for fn,sha in c.M['refs'].items():require(a.sha(h/fn)==sha,'ref hash '+fn)
    cv=c.preflight(root/'data');dem=np.load(root/'data/static.npz',allow_pickle=False)['dem'].astype(float);require(dem.shape==(70,35) and np.isfinite(dem).all(),'DEM shape')
    rows=pd.read_csv(root/'NIGHT24_audit/all_runs.csv',dtype={'fold':str,'name':str,'compact_sha256':str});require(rows.name.is_unique,'duplicate run names');rr=rows.set_index('name').to_dict('index');cache=args.aws.resolve()/'night24/predictions'/s.CAMPAIGN
    def family(f,t):
        result=[]
        for lane,g in s.FAMILIES:
            pp=[]
            for seed in (0,1):
                n=f'night24_{lane}_{g}_s{seed}_f{f}';require(n in rr and rr[n]['status']=='ok','missing run '+n);path=(h/'train/runs'/n if lane=='local' else cache/lane/n)/'compact.npz';require(a.sha(path)==rr[n]['compact_sha256'],'compact hash '+n)
                with np.load(path,allow_pickle=False) as z:require(np.array_equal(z['times'].astype(str),t),'times '+n);v=z['uv'].astype(float)
                require(v.shape==(len(t),70,35,2) and np.isfinite(v).all(),'shape '+n);pp.append(v)
            result.append((pp[0]+pp[1])*.5)
        return result
    focus_names=['uv128_ridge','uv192_oro_ridge','uv192_convnext'];fw=s.recipe(.45,focus_names,focus_fraction=.5);gw=s.recipe(.60)
    base_days={};counts={};daily={};component={};all_scores={};blocks={}
    with np.load(HERE/'history26_validation.npz',allow_pickle=False) as hz:
        for f in FOLDS:
            ts,ev,y,b,bs=cv[f];t=ts[ev];y=y.astype(float);b=b.astype(float)
            with np.load(h/('fusion12_ref.npz' if f in RECENT else 'proxy_oof.npz'),allow_pickle=False) as z:require(np.array_equal(z[f't{f}'].astype(str),t),'reference times');ref=z[f'p{f}'].astype(float)
            hist={}
            if f in RECENT:
                require(np.array_equal(hz[f't{f}'].astype(str),t),'history time mismatch');hist={g:hz[f'{g}_{f}'].astype(float) for g in meta['groups']}
            r_uv=ref[...,2:];preds=[r_uv,r_uv+(b[...,2:]-r_uv)/.30]+family(f,t);raw=b.copy();raw[...,2:]=s.combine(preds,s.recipe(.50));night=b.copy();night[...,2:]=s.combine(preds,s.PRIOR)
            require(abs(a.score(raw,y)-a.score(night,y)-a.EXPECTED[f])<2e-6,'STACK25 score mismatch')
            champ=final27(raw,hist);d=a.score(champ,y)-a.score(raw,y);require(abs(d-EXPECTED_FINAL[f])<2e-6,f'FINAL27 score mismatch F{f}: {d}')
            print('FINAL27 VERIFIED',f,a.score(champ,y),d,flush=True);all_scores[str(f)]=a.score(champ,y)
            base_days[f],counts[f]=a.daily_ss(champ,y,t);daily[f]={};blocks[f]=np.array(sorted(set(a.days(t))))
            focus=s.combine(preds,fw);high=s.combine(preds,gw)
            if f in RECENT:
                for name in RH:
                    q=rh_transform(name,champ,ref,hist);v,_=a.daily_ss(q,y[...,:1],t);daily[f]['rh_'+name]=v
            for name in UV:
                if f not in RECENT and name.startswith('attention'):continue
                q=uv_transform(name,champ,raw,focus,high,hist,dem);v,_=a.daily_ss(q,y[...,2:],t);daily[f]['uv_'+name]=v
    records=[]
    for r,u in itertools.product(RH,UV):
        ds={};ci={};half={};proxy={}
        for f in RECENT:
            q=base_days[f].copy();q[:,:1]=daily[f]['rh_'+r];q[:,2:]=daily[f]['uv_'+u];n=counts[f];ds[str(f)],ci[str(f)]=assess(base_days[f],q,n,list(range(4)),f)
            # Consecutive half-fold diagnostics, not new independent validation.
            for j,ix in enumerate(np.array_split(np.arange(len(n)),2)):
                half[f'{f}_{j}']=a.delta_from_ss(base_days[f][ix],q[ix],n[ix],list(range(4)))
        for f in (6,2):
            if 'uv_'+u in daily[f]:proxy[str(f)]=a.delta_from_ss(base_days[f][:,2:],daily[f]['uv_'+u],counts[f],[2,3])
        mean=float(np.mean(list(ds.values())));worst=min(ds.values());p10=min(v[0] for v in ci.values());proxy_ok=len(proxy)==2 and min(proxy.values())>=-1e-10
        # No automatic promotion of unvalidated attention correction, even if strong in June.
        eligible=mean>=.00050 and worst>=.00020 and p10>0 and min(half.values())>=-.00010 and proxy_ok
        records.append(dict(rh=r,uv=u,delta_recent=ds,ci=ci,half=half,uv_proxy=proxy,mean_recent=mean,worst_recent=worst,eligible=bool(eligible)))
    records.sort(key=lambda r:(r['eligible'],r['mean_recent']+.5*r['worst_recent']),reverse=True);chosen=next((r for r in records if r['eligible']),None)
    c.atomic(out/'rankings.json',records);pd.DataFrame([{'rh':r['rh'],'uv':r['uv'],'mean_recent':r['mean_recent'],'worst_recent':r['worst_recent'],'eligible':r['eligible'],**{f'F{f}':r['delta_recent'].get(str(f),r['uv_proxy'].get(str(f))) for f in FOLDS}} for r in records]).to_csv(out/'scores.csv',index=False)
    print(pd.read_csv(out/'scores.csv').head(16).to_string(index=False),flush=True);print('BEST',records[0],flush=True)
    manifest={'champion_sha256':FINAL_SHA,'selected':chosen,'base_scores':all_scores,'gate':{'mean_recent':.00050,'worst_recent':.00020,'p10_positive':True,'half_min':-.00010,'proxy_nonnegative':True},'limitations':'Repeated F0/F1; half folds and bootstrap descriptive. F2/F6 wind-only proxy. Attention diagnostics lack May validation. No test fitting, no AWS requests, no automatic upload.'}
    if chosen:
        # Only inference after selection. Recover full variants by the same validated weights.
        with np.load(root/'data/test.npz',allow_pickle=False) as z:t=z['times'].astype(str);t=t[np.array([int(v[-2:])%3==0 for v in t])]
        ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in t for i in range(70) for j in range(35)]);require(len(ids)==646800,'row count')
        bp=root/'FULL20_candidates/submission_full20_rh30_uv30.csv';rp=root/'FULL20_candidates/submission_full20_rh30.csv';require(a.sha(bp)==s.BASE_SHA and a.sha(rp)==s.RH_SHA,'FULL20 hashes')
        refp=root/'full20/fusion12_frozen.csv'
        if not refp.is_file():
            found=list((root/'full20').rglob('fusion12_frozen.csv'));require(len(found)==1,'missing frozen FUSION12');refp=found[0]
        fm=json.loads((root/'FULL20_candidates/FULL20_manifest.json').read_text());expected=next((fm[k] for k in ('base_sha256','fusion12_sha256','champion_sha256') if k in fm),None);require(expected and a.sha(refp)==expected,'FUSION12 hash')
        sample=root/'data/sample_submission.csv';require(a.sha(sample)==c.M['data']['sample_submission.csv'],'sample hash')
        frames=[pd.read_csv(v,dtype={'id':str}) for v in (cp,fp,bp,refp,sample)]
        for df in frames:require(list(df)==['id','RH','T','U','V'] and np.array_equal(df.id.to_numpy(),ids),'CSV ids')
        raw,champ,b,ref=[df[['RH','T','U','V']].to_numpy(dtype=float).reshape(len(t),70,35,4) for df in frames[:4]]
        with np.load(HERE/'history26_full.npz',allow_pickle=False) as hz:
            require(np.array_equal(hz['tfull'].astype(str),t),'history FULL alignment');hist={g:hz[f'{g}_full'].astype(float) for g in meta['groups']}
        require(np.max(np.abs(final27(raw,hist)-champ))<2e-7,'FINAL27 CSV reconstruction')
        r_uv=ref[...,2:];preds=[r_uv,r_uv+(b[...,2:]-r_uv)/.30]+family('full',t);require(np.max(np.abs(s.combine(preds,s.recipe(.50))-raw[...,2:]))<2e-7,'GLOBAL50 FULL reconstruction')
        q=champ.copy();q[...,:1]=rh_transform(chosen['rh'],champ,ref,hist);q[...,2:]=uv_transform(chosen['uv'],champ,raw,s.combine(preds,fw),s.combine(preds,gw),hist,dem)
        require(np.isfinite(q).all(),'nonfinite');df=frames[1].copy();df[['RH','T','U','V']]=q.reshape(-1,4);dst=out/'submission_final28.csv';tmp=dst.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');tmp.replace(dst);check=pd.read_csv(dst,dtype={'id':str});require(np.array_equal(check.id.to_numpy(),ids) and np.isfinite(check[['RH','T','U','V']].to_numpy()).all() and np.max(np.abs(check[['RH','T','U','V']].to_numpy()-q.reshape(-1,4)))<1e-7,'CSV output mismatch');manifest.update(file=dst.name,sha256=a.sha(dst));print('BUILT',dst,flush=True)
    else:print('NO CANDIDATE PASSED. KEEP SUBMISSIONS.',flush=True)
    c.atomic(out/'manifest.json',manifest)
    with zipfile.ZipFile(out/'FINAL28_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ('manifest.json','scores.csv','rankings.json'):z.write(out/f,f)
    print('REPORT',out/'FINAL28_REPORT.zip',flush=True)

if __name__=='__main__':main()
