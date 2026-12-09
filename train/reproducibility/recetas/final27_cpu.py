"""FINAL27: CPU-only audit of filtered historical temperature corrections to STACK25 GLOBAL50.
No training, AWS requests, or uploads. Select using historical validation only.
"""
from pathlib import Path
import argparse, json, sys, zipfile, hashlib, itertools
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

FOLDS=(6,2,1,0); RECENT=(1,0)
SCALE=np.array([25.360,2.0652,2.6776,2.0876],dtype=np.float64)
CHAMP_SHA='ac71edaa0b55df8acab6bebd326560b51a9b0a1d2e8e8f8acc2b52a4d6a137ba'
EXPECTED={6:.00035489301473834445,2:.0007795948492628213,1:.0005229617613285442,0:.00006806015191834769}
HERE=Path(__file__).resolve().parent

def require(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def score(p,y):return float(1-np.mean(np.sqrt(np.mean((p-y)**2,axis=(0,1,2)))/SCALE))
def days(t):return np.array([x[:8] for x in t])

def recipe(name,group,mode,weight=0.,source=None,sigma=None):
    return dict(name=name,group=group,mode=mode,weight=weight,source=source,sigma=sigma)

def recipes():
    z=[recipe('rh_keep','RH','keep'),recipe('t_keep','T','keep'),recipe('uv_keep','UV','keep')]
    for w in (.15,.45,.60):z.append(recipe(f'rh_specialist_{int(w*100)}','RH','rh_weight',w))
    for g,hs in [('RH',('thermo_pool','ssl_pool','attention_pool')),('T',('temp_local','temp_pool','thermo_pool','ssl_pool','attention_pool')),('UV',('ssl_pool','attention_pool'))]:
        for h in hs:
            for w in ((.05,.10) if g=='UV' else (.10,.25)):
                z.append(recipe(f'{g.lower()}_{h}_{int(w*100)}',g,'history',w,h))
    for sig in (.5,1.):
        for w in (.15,.30,-.15):z.append(recipe(f'uv_spatial_{sig}_{w}','UV','spatial',w,sigma=sig))
    for w in (.15,.30):z.append(recipe(f'uv_time_{w}','UV','time',w))
    # An existing ensemble difference can be attenuated at one spatial scale,
    # without fitting any parameter on a particular month.
    for w in (.15,-.15):z.append(recipe(f'uv_band_{w}','UV','band',w,sigma=1.))
    # New: smooth only the historical correction, not the temperature field.
    # Fixed restricted set from preliminary historical diagnostics; no test fitting.
    for sig,w in ((1.,.20),(2.,.20),(2.,.30),(4.,.30)):
        z.append(recipe(f't_temp_pool_residual_{sig}_{w}','T','history_residual',w,'temp_pool',sig))
    return z

COLS={'RH':[0],'T':[1],'UV':[2,3]}

def transform(r,p,t,ref,base,history,meta):
    cs=COLS[r['group']]; x=p[...,cs].astype(np.float64); w=r['weight']; m=r['mode']
    if m=='keep':return x
    if m=='rh_weight':q=ref[...,cs]+(w/.30)*(x-ref[...,cs])
    elif m=='history':
        channels=meta['groups'][r['source']]['channels'];h=history[r['source']][...,[channels.index(c) for c in cs]]
        require(h.shape==x.shape,'history shape');q=x+w*(h-x)
    elif m=='history_residual':
        channels=meta['groups'][r['source']]['channels'];h=history[r['source']][...,[channels.index(c) for c in cs]]
        require(h.shape==x.shape,'history residual shape');q=x+w*gaussian_filter(h-x,(0,r['sigma'],r['sigma'],0),mode='nearest')
    elif m=='spatial':q=x+w*(gaussian_filter(x,(0,r['sigma'],r['sigma'],0),mode='nearest')-x)
    elif m=='band':
        d=x-base[...,cs];q=x+w*(d-gaussian_filter(d,(0,r['sigma'],r['sigma'],0),mode='nearest'))
    elif m=='time':
        # Only use actual 3-hour neighbors; never cross missing timestamps.
        dt=np.array([s[:4]+'-'+s[4:6]+'-'+s[6:8]+'T'+s[8:]+':00' for s in t],dtype='datetime64[h]');delta=np.diff(dt).astype('timedelta64[h]').astype(int)
        acc=x.copy();count=np.ones(len(x));i=np.flatnonzero(delta==3);acc[i]+=x[i+1];acc[i+1]+=x[i];count[i]+=1;count[i+1]+=1
        q=x+w*(acc/count[:,None,None,None]-x)
    else:raise ValueError(m)
    if r['group']=='RH':q=np.clip(q,0,100)
    require(np.isfinite(q).all(),'nonfinite transform');return q

def daily_ss(pred,y,t):
    d=days(t);ud=np.unique(d);e=(pred-y)**2
    return np.stack([e[d==v].sum(axis=(0,1,2)) for v in ud]),np.array([(d==v).sum()*y.shape[1]*y.shape[2] for v in ud])
def delta_from_ss(b,q,n,cs):return float(((np.sqrt(b.sum(0)/n.sum())-np.sqrt(q.sum(0)/n.sum()))/SCALE[cs]).sum()/4)
def bootstrap(b,q,n,cs,f):
    rng=np.random.default_rng(2600+f); ix=rng.integers(len(n),size=(5000,len(n)));den=n[ix].sum(1)[:,None]
    d=((np.sqrt(b[ix].sum(1)/den)-np.sqrt(q[ix].sum(1)/den))/SCALE[cs]).sum(1)/4
    return [float(x) for x in np.quantile(d,[.10,.50,.90])]

def selftest():
    rng=np.random.default_rng(26); t=np.array(['2024060100','2024060103','2024060109','2024060200']);p=rng.normal(size=(4,7,5,4));p[...,0]+=50;y=p+rng.normal(size=p.shape);base=p+.1;ref=p-.1
    hist={'foo':p+.2};meta={'groups':{'foo':{'channels':[0,1,2,3]}}}
    for r in [recipe('a','RH','rh_weight',.45),recipe('b','T','history',.1,'foo'),recipe('c','UV','spatial',.15,sigma=.5),recipe('d','UV','band',-.15,sigma=1.),recipe('e','UV','time',.3),recipe('f','T','history_residual',.30,'foo',4.)]:
        cs=COLS[r['group']];q=transform(r,p,t,ref,base,hist,meta);b,n=daily_ss(p[...,cs],y[...,cs],t);v,_=daily_ss(q,y[...,cs],t);pp=p.copy();pp[...,cs]=q;require(abs(delta_from_ss(b,v,n,cs)-(score(pp,y)-score(p,y)))<1e-12,'daily score mismatch');require(len(bootstrap(b,v,n,cs,0))==3,'bootstrap')
    print('SELFTEST OK',len(recipes()),'fixed channel recipes')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ml',type=Path);ap.add_argument('--aws',type=Path);ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    if a.selftest:selftest();return
    require(a.ml and a.aws,'--ml and --aws required');root=a.ml.resolve();h=root/'night24';sys.path.insert(0,str(h));import night24_common as c;import stack25_cpu as s
    require(c.H==h,'unexpected module');out=root/'FINAL27_audit';out.mkdir(exist_ok=True)
    meta=json.loads((HERE/'history26.json').read_text());require(sha(HERE/'history26_validation.npz')==meta['sha256']['history26_validation.npz'],'history validation hash')
    cp=root/'STACK25_audit/submission_stack25_01.csv';require(sha(cp)==CHAMP_SHA,'STACK25 champion hash mismatch')
    for fn,digest in c.M['refs'].items():require(c.sha(h/fn)==digest,'reference hash '+fn)
    cv=c.preflight(root/'data');rows=pd.read_csv(root/'NIGHT24_audit/all_runs.csv',dtype={'fold':str,'name':str,'compact_sha256':str});require(rows.name.is_unique,'duplicate run names');rr=rows.set_index('name').to_dict('index');cache=a.aws.resolve()/'night24/predictions'/s.CAMPAIGN
    def family(f,t):
        result=[]
        for lane,g in s.FAMILIES:
            pp=[]
            for seed in (0,1):
                n=f'night24_{lane}_{g}_s{seed}_f{f}';require(n in rr and rr[n]['status']=='ok','missing successful run '+n);path=(h/'train/runs'/n if lane=='local' else cache/lane/n)/'compact.npz';require(sha(path)==rr[n]['compact_sha256'],'compact hash '+n)
                with np.load(path,allow_pickle=False) as z:require(np.array_equal(z['times'].astype(str),t),'times '+n);v=z['uv'].astype(np.float64)
                require(v.shape==(len(t),70,35,2) and np.isfinite(v).all(),'shape '+n);pp.append(v)
            result.append((pp[0]+pp[1])*.5)
        return result
    rs=recipes();details={r['name']:{} for r in rs};base_days={};counts={};dscores={};w=s.recipe(.50)
    with np.load(HERE/'history26_validation.npz',allow_pickle=False) as hz:
        for f in FOLDS:
            ts,ev,y,b,bs=cv[f];t=ts[ev];y=y.astype(np.float64);b=b.astype(np.float64)
            with np.load(h/('fusion12_ref.npz' if f in RECENT else 'proxy_oof.npz'),allow_pickle=False) as z:require(np.array_equal(z[f't{f}'].astype(str),t),'reference times');ref=z[f'p{f}'].astype(np.float64)
            base_uv=b[...,2:];r_uv=ref[...,2:];p=b.copy();p[...,2:]=s.combine([r_uv,r_uv+(base_uv-r_uv)/.30]+family(f,t),w)
            night=b.copy();night[...,2:]=s.combine([r_uv,r_uv+(base_uv-r_uv)/.30]+family(f,t),s.PRIOR)
            ds=score(p,y)-score(night,y);require(abs(ds-EXPECTED[f])<2e-6,f'STACK25 reconstruction F{f} {ds}');print('STACK25 VERIFIED',f,score(p,y),ds,flush=True)
            base_days[f],counts[f]=daily_ss(p,y,t);dscores[f]=score(p,y)
            hist={}
            if f in RECENT:
                require(np.array_equal(hz[f't{f}'].astype(str),t),'history alignment');hist={g:hz[f'{g}_{f}'].astype(np.float64) for g in meta['groups']}
            for r in rs:
                if f not in RECENT and (r['group']!='UV' or r['mode']=='history'):continue
                cs=COLS[r['group']];q=transform(r,p,t,ref,b,hist,meta);v,_=daily_ss(q,y[...,cs],t);bb=base_days[f][:,cs];n=counts[f];details[r['name']][f]={'delta':delta_from_ss(bb,v,n,cs),'ss':v,'ci':bootstrap(bb,v,n,cs,f)}
    table=[];groups={g:[] for g in COLS}
    for r in rs:
        v=details[r['name']];d={str(f):v[f]['delta'] for f in v};ci={str(f):v[f]['ci'] for f in v};recent=np.array([d[str(f)] for f in RECENT]);expected_folds=FOLDS if r['group']=='UV' else RECENT
        # Historical UV has only two folds; diagnostic, not promotable.
        eligible=r['mode']=='keep' or (all(f in v for f in expected_folds) and min(d[str(f)] for f in expected_folds)>0 and all(ci[str(f)][0]>=0 for f in RECENT))
        row={**r,'deltas':d,'ci_10_50_90':ci,'mean_recent':float(recent.mean()),'worst_recent':float(recent.min()),'eligible_component':bool(eligible)};table.append(row)
        if eligible:groups[r['group']].append(row)
    # Combine one fixed transform per disjoint variable group; no tuning of weights.
    combos=[]
    for rrh,rt,ruv in itertools.product(*(groups[g] for g in COLS)):
        parts=[rrh,rt,ruv];dd={};ci={}
        for f in RECENT:
            q=base_days[f].copy()
            for r in parts:q[:,COLS[r['group']]]=details[r['name']][f]['ss']
            dd[str(f)]=delta_from_ss(base_days[f],q,counts[f],list(range(4)));ci[str(f)]=bootstrap(base_days[f],q,counts[f],list(range(4)),f)
        mean=float(np.mean(list(dd.values())));worst=min(dd.values());gate=mean>=.00070 and worst>=.00025 and min(v[0] for v in ci.values())>0
        combos.append(dict(parts=[r['name'] for r in parts],delta_recent=dd,ci_10_50_90=ci,mean_recent=mean,worst_recent=worst,uv_proxy={str(f):ruv['deltas'].get(str(f)) for f in (6,2)},eligible=bool(gate)))
    combos.sort(key=lambda r:(r['eligible'],r['mean_recent']+.5*r['worst_recent']),reverse=True);chosen=next((r for r in combos if r['eligible']),None)
    c.atomic(out/'channel_results.json',table);c.atomic(out/'combinations.json',combos);pd.DataFrame([{**{k:r[k] for k in ('name','group','mode','mean_recent','worst_recent','eligible_component')},**{f'F{f}':r['deltas'].get(str(f)) for f in FOLDS}} for r in table]).to_csv(out/'scores.csv',index=False)
    print(pd.read_csv(out/'scores.csv').sort_values('mean_recent',ascending=False).to_string(index=False),flush=True);print('BEST',combos[0],flush=True)
    manifest={'champion_sha256':CHAMP_SHA,'selected':chosen,'thresholds':{'mean_recent':.00070,'worst_recent':.00025,'bootstrap_10pct_positive':True},'limitations':'New temperature residual recipes chosen after preliminary inspection of F0/F1, not independent validation; F0/F1 reused; F2/F6 proxy wind only; historical attention protocol differs; day bootstrap descriptive after selection; no test fitting or automatic upload.'}
    if chosen:
        require(sha(HERE/'history26_full.npz')==meta['sha256']['history26_full.npz'],'history full hash');require(sha(root/'data/sample_submission.csv')==c.M['data']['sample_submission.csv'],'sample hash')
        with np.load(root/'data/test.npz',allow_pickle=False) as z:t=z['times'].astype(str);t=t[np.array([int(v[-2:])%3==0 for v in t])]
        ids=np.array([f'{v}_{i:02d}_{j:02d}' for v in t for i in range(70) for j in range(35)]);require(len(ids)==646800,'test row count')
        bp=root/'FULL20_candidates/submission_full20_rh30_uv30.csv';rp=root/'FULL20_candidates/submission_full20_rh30.csv';require(sha(bp)==s.BASE_SHA and sha(rp)==s.RH_SHA,'FULL20 CSV hash')
        # RH30 CSV already contains 30% RH specialist. Original FUSION12 RH is
        # recovered from the frozen CSV in full20, if present, or the explicit file.
        fp=root/'full20/fusion12_frozen.csv'
        if not fp.is_file():
            found=list((root/'full20').rglob('fusion12_frozen.csv'));require(len(found)==1,'missing FUSION12 frozen CSV');fp=found[0]
        # The original path/hash is independently checked by the FULL20 manifest.
        fm=json.loads((root/'FULL20_candidates/FULL20_manifest.json').read_text());
        expected_fusion_sha=None
        for k in ('base_sha256','fusion12_sha256','champion_sha256'):
            if k in fm:expected_fusion_sha=fm[k];break
        require(expected_fusion_sha is not None and sha(fp)==expected_fusion_sha,'FUSION12 original hash; check manifest path')
        frames=[pd.read_csv(v,dtype={'id':str}) for v in (cp,bp,fp,root/'data/sample_submission.csv')]
        for df in frames:require(list(df)==['id','RH','T','U','V'] and np.array_equal(df.id.to_numpy(),ids),'CSV alignment')
        p,b,ref=[df[['RH','T','U','V']].to_numpy(dtype=np.float64).reshape(len(t),70,35,4) for df in frames[:3]];q=p.copy()
        with np.load(HERE/'history26_full.npz',allow_pickle=False) as z:
            require(np.array_equal(z['tfull'].astype(str),t),'history FULL alignment');hist={g:z[f'{g}_full'].astype(np.float64) for g in meta['groups']}
            for name in chosen['parts']:
                r=next(r for r in rs if r['name']==name);q[...,COLS[r['group']]]=transform(r,p,t,ref,b,hist,meta)
        df=frames[0].copy();df[['RH','T','U','V']]=q.reshape(-1,4);dst=out/'submission_final27.csv';tmp=dst.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.8f',lineterminator='\r\n');tmp.replace(dst);check=pd.read_csv(dst,dtype={'id':str});require(np.array_equal(check.id.to_numpy(),ids) and np.isfinite(check[['RH','T','U','V']].to_numpy()).all() and np.max(np.abs(check[['RH','T','U','V']].to_numpy()-q.reshape(-1,4)))<1e-7,'output CSV check');manifest.update(file=dst.name,sha256=sha(dst));print('BUILT',dst,flush=True)
    else:print('NO CANDIDATE PASSED. SAVE SUBMISSIONS.',flush=True)
    c.atomic(out/'manifest.json',manifest)
    with zipfile.ZipFile(out/'FINAL27_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ('manifest.json','channel_results.json','combinations.json','scores.csv'):z.write(out/f,f)
    print('REPORT',out/'FINAL27_REPORT.zip',flush=True)

if __name__=='__main__':main()
