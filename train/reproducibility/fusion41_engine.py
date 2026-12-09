"""Candidate full inference graph, reconstructed from original recipes.
No reads of historical forecast predictions in predict(). Validate against official test before activation.
"""
from pathlib import Path
import os,sys,json,hashlib,tempfile,subprocess,zipfile
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent;N=R/'neural';REC=R/'recetas';ROOT=R.parent.parent
sys.path.insert(0,str(REC))
import final28_cpu as f28
import final29_cpu as f29
import analog31_cpu as a31
import stack25_cpu as s25
from inference_tail import FinalModel,fusion41
from neural.worker import frozen_temporal_stats
SCALE=np.array([25.360,2.0652,2.6776,2.0876]);COLS=['RH','T','U','V']
DATA_HASH={'train.npz':'f5120b7a7cf5661e8e4143a726f2d22d13905d11d878afb60c8ff5cd02444844','static.npz':'0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165','test.npz':'97894492e5caae72e45b09f0d4d8bd87e03c12e5029f33d276b353870aa5c0bd','sample_submission.csv':'507d20c815b09f253b43696dc611312355672f1552d2b313e940b32f7f0ca6a7'}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def need(c,m):
    if not c:raise RuntimeError(m)
def pair(fmt,seeds=(0,1)):return [fmt.format(s=s) for s in seeds]
PLAN=js(N/'engines/r17/r17_meta_plan.json');STACK=js(REC/'STACK10_manifest.json');FULL=js(REC/'FULL20_manifest.json');EXTRA=js(N/'extra_members.json')
R17=PLAN['candidates']['selected']['members'];R30=pair('full_r30_ssl_split_s{s}');TEMP=['fusion11_control_s0_full','fusion11_temporal_s0_full','fusion12_att6_s0_full'];LOCAL=['local_seed_full']
STGROUPS={g:[v['name'] for v in STACK['source'] if v['group']==g] for g in STACK['groups'][1:8]}
for g,v,w in [('dual192','dual',192),('dual256','dual',256),('uv128','uv',128)]:STGROUPS[g]=[r['name'] for r in STACK['full_queue'] if r['variant']==v and r['width']==w]
N24=[pair(f'night24_{lane}_{g}_s{{s}}_ffull') for lane,g in s25.FAMILIES]
RH20=[m['name'] for m in FULL['models'] if '_rh128_' in m['name']];UV20=[m['name'] for m in FULL['models'] if '_uv256_' in m['name']]
ORO=['oro192_ridge_full','oro192_ridge_rep1_full'];FLAT=['flat192_long_full','flat192_long_rep1_full'];THIST=['night08_local_temp_w64_s2_full','night08_cloudB_temp_w64_s0_full']
F05=[n for g in ('thermo','temp','ssl16') for n in pair(f'night08_local_{g}_w64_s{{s}}_full')]
DATA05=sorted(set(EXTRA+sum(STGROUPS.values(),[])+sum(N24,[])+RH20+UV20+ORO+FLAT+THIST+F05))
GROUPS={'r17':R17,'r30':R30,'data05':DATA05,'temporal':TEMP,'local':LOCAL}
ALL=sum(GROUPS.values(),[])

def expected_files():
    result={r['name']:r['verified'] for r in js(ROOT/'evidence/r17_recovery_report.json')['runs']}
    for r in js(ROOT/'evidence/delivery_manifest.json')['runs']:
        if r['group']=='R17':continue
        d={Path(v['file']).name:v['sha256'] for v in r.get('exported',[]) if Path(v['file']).name in ('args.json','model.pt','stats.npz','result.json','manifest.json')}
        if d:result[r['name']]=d
    return result

def resolve_runs(roots):
    # Accept exact directory names, and the original R17 full_ prefix.
    wanted=set(ALL);paths={n:[] for n in ALL};expected=expected_files()
    for root in map(Path,roots):
        if not root.exists():continue
        for dp,ds,fs in os.walk(root):
            ds[:]=[d for d in ds if d not in ('.git','.venv','node_modules','__pycache__','s3_cache')];p=Path(dp);n=p.name
            if n not in wanted and n.startswith('full_') and n[5:] in R17:n=n[5:]
            if n in wanted and ('model.pt' in fs or 'stats.npz' in fs):paths[n].append(p.resolve());ds[:]=[]
    chosen={};issues={};unverified=[]
    for n,ps in paths.items():
        hits=[];req=expected.get(n)
        for p in dict.fromkeys(ps):
            if req:
                if not all((p/k).is_file() and sha(p/k)==h for k,h in req.items()):continue
                sig=tuple(sorted(req.items()))
            else:
                if not all((p/k).is_file() for k in ('args.json','stats.npz','model.pt')):continue
                c=js(p/'args.json')
                if c.get('name')!=n or c.get('full') is not True:continue
                sig=tuple((k,sha(p/k)) for k in ('args.json','stats.npz','model.pt'))
            hits.append((p,sig))
        if not hits:issues[n]='missing or hash mismatch';continue
        if len(set(s for _,s in hits))>1:issues[n]='conflicting checkpoint candidates; choose exact original';continue
        chosen[n]=str(hits[0][0]);
        if not req:unverified.append(n)
    return chosen,issues,unverified

def freeze(data,out):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for f in ('train.npz','static.npz'):need(sha(data/f)==DATA_HASH[f],'official data hash '+f)
    tr=load(data/'train.npz');X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str)
    np.savez_compressed(out/'temporal_stats.npz',**frozen_temporal_stats(data/'train.npz',load(data/'static.npz')))
    # Exact ANALOG30 training formula, all official labels earlier than 2024070200.
    h=np.array([int(k[-2:]) for k in t]);ix=np.flatnonzero((h%3==0)&(t<'2024070200'));xx=X[...,2:].astype(float);mu=xx[ix].mean((0,1,2));sd=np.maximum(xx[ix].std((0,1,2)),1e-8);xx=((xx-mu)/sd).reshape(len(t),-1);d={'mu':mu,'sd':sd}
    for k in range(0,24,3):
        it=ix[h[ix]==k];z=xx[it];n=z.shape[1];kernel=np.exp(-cdist(z,z,'sqeuclidean')/(.7*n))+.3*(z@z.T)/n;target=Y[it,...,2:].reshape(len(it),-1).astype(float);m=target.mean(0);coef=solve(kernel+.20*np.eye(len(it)),target-m,assume_a='pos');d.update({f'z{k}':z,f'm{k}':m,f'c{k}':coef})
    np.savez_compressed(out/'analog_state.npz',**d)
    report={'train_sha256':DATA_HASH['train.npz'],'static_sha256':DATA_HASH['static.npz'],'cutoff':'2024070200','rows':len(ix),'assets':{f:sha(out/f) for f in ('temporal_stats.npz','analog_state.npz')}};(out/'fit_manifest.json').write_text(json.dumps(report,indent=2));return report

def analog_predict(X,t,state):
    s=state;zz=((X[...,2:].astype(float)-s['mu'])/s['sd']).reshape(len(t),-1);h=np.array([int(k[-2:]) for k in t]);out=np.empty((len(t),70,35,2),float)
    for k in np.unique(h):
        ii=np.flatnonzero(h==k);z=s[f'z{k}'];q=zz[ii];d=z.shape[1];ker=np.exp(-cdist(q,z,'sqeuclidean')/(.7*d))+.3*(q@z.T)/d;out[ii]=(ker@s[f'c{k}']+s[f'm{k}']).reshape(len(ii),70,35,2)
    return out

def assemble(get,X,t,analog,stage=None):
    """get(name) provides freshly computed, aligned predictions. stage optionally logs outputs."""
    stage=stage or (lambda n,p:None)
    def mean(names):return np.mean([np.asarray(get(n),dtype=np.float64) for n in names],axis=0)
    def rounded(p,d=8):return np.round(p.astype(np.float64),d)
    def mix(b,p,w):q=(1-np.asarray(w))*b+np.asarray(w)*p;q[...,0]=q[...,0].clip(0,100);return rounded(q)
    r17=rounded(get('R17'),5);stage('R17',r17)
    b=mix(r17,mean(R30),.1);stage('FUSION02',b)
    q=mean(pair('full_data01_warp_spacetime_s{s}'));q[...,2:]=mean(pair('full_data01_moe_spacetime_s{s}'))[...,2:];b=mix(b,q,.2);stage('FUSION03B',b)
    q=mean(pair('full_data03_warp_dual_s{s}'));q[...,3]=mean(pair('full_data03_moe_stweighted45_s{s}'))[...,3];b=mix(b,q,[.1,.35,.2,.35]);stage('FUSION04B',b)
    q=b.copy()
    for g,j in [('thermo',0),('temp',1),('ssl16',3)]:q[...,j]=mean(pair(f'night08_local_{g}_w64_s{{s}}_full'))[...,j]
    b=mix(b,q,[.2,.3,0,.3]);stage('FUSION05B',b)
    q=b.copy()
    for g,j in [('thermo',0),('temp',1),('ssl16',2),('dual',3)]:q[...,j]=mean(pair(f'fusion06_local_{g}_w128_s{{s}}_full',(0,2)))[...,j]
    b=mix(b,q,[.2,.4,.3,.2]);stage('FUSION06B',b)
    w=np.asarray(STACK['weights']);q=b*w[:,0]
    for i,g in enumerate(STACK['groups'][1:],1):q+=mean(STGROUPS[g])*w[:,i]
    q[...,0]=q[...,0].clip(0,100);b=rounded(q);stage('STACK10',b)
    b=rounded(.85*b+.05*get(TEMP[0]).astype(float)+.10*get(TEMP[1]).astype(float));stage('FUSION11',b)
    b=mix(b,get(TEMP[2]).astype(float),.10);stage('FUSION12',b)
    q=b.copy();q[...,0]+=.30*(mean(RH20)[...,0]-b[...,0]);q=rounded(q);q[...,2:]=s25.combine([b[...,2:],mean(UV20)[...,2:]]+[mean(p)[...,2:] for p in N24],s25.recipe(.50));b=rounded(q);stage('STACK25',b)
    hist={'temp_pool':mean(THIST)[...,1:2],'attention_pool':mean(TEMP)}
    b=rounded(f28.final27(b,hist));stage('FINAL27',b)
    q29=b.copy();q29[...,:1]=f29.rh_transform('vapor_smooth',b,{});q29[...,2:]=f29.uv_transform('attention_UV',b,b,None,None,hist,None);q29=rounded(q29);stage('FINAL29',q29)
    q31=rounded(a31.transform(b,analog,'vapor',.1,.1,2.));stage('ANALOG31',q31)
    b=rounded(.5*(q29+q31));stage('HYBRID32',b)
    q=fusion41(b,*[get(n).astype(float) for n in ORO+FLAT+LOCAL]);q=rounded(q);stage('FUSION41',q);return q

class FusionEngine:
    def __init__(self,weights,assets,static=None,device='cuda'):
        self.weights=[Path(x) for x in ([weights] if isinstance(weights,(str,Path)) else weights)];self.assets=Path(assets);self.static=Path(static or R/'correctores/static.npz');self.device=device
        need(sha(self.static)==DATA_HASH['static.npz'],'static hash mismatch');self.st=load(self.static);self.runs,self.issues,self.unverified=resolve_runs(self.weights);need(not self.issues,'Missing/ambiguous models: '+json.dumps(self.issues));m=js(self.assets/'fit_manifest.json');need(m['train_sha256']==DATA_HASH['train.npz'] and m['static_sha256']==DATA_HASH['static.npz'],'assets provenance');need(all(sha(self.assets/f)==h for f,h in m['assets'].items()),'asset mismatch');self.analog=load(self.assets/'analog_state.npz');self.final=FinalModel()
        for group in ('r17','r30','data05'):
            d=N/'engines'/group;need(all((d/f).is_file() and sha(d/f)==h for f,h in js(d/'source_manifest.json').items()),'missing or changed original source '+group)
    def predict(self,X,t,tt=None,version='init53',stage=None):
        X=np.asarray(X,dtype=np.float32);t=np.asarray(t).astype(str);need(X.shape==(len(t),17,13,4) and len(t)>0 and np.isfinite(X).all() and np.all(t[1:]>t[:-1]),'invalid GFS');pd.to_datetime(t,format='%Y%m%d%H',errors='raise');tt=t[np.array([int(k[-2:])%3==0 for k in t])] if tt is None else np.asarray(tt).astype(str);ids=np.searchsorted(t,tt);need(len(tt)>0 and np.all(ids<len(t)) and np.array_equal(t[ids],tt) and np.all(tt[1:]>tt[:-1]) and all(int(k[-2:])%3==0 for k in tt),'invalid evaluation timestamps')
        with tempfile.TemporaryDirectory(prefix='burrosmx_') as tmp:
            d=Path(tmp);np.savez(d/'input.npz',X=X,times=t,indices=ids)
            for group,names in GROUPS.items():
                (d/'runs.json').write_text(json.dumps({n:self.runs[n] for n in names}));subprocess.run([sys.executable,str(N/'worker.py'),'--group',group,'--runs',str(d/'runs.json'),'--input',str(d/'input.npz'),'--static',str(self.static),'--out',str(d),'--temporal-stats',str(self.assets/'temporal_stats.npz'),'--device',self.device],check=True)
            get=lambda n:np.load(d/(n+'.npy'),allow_pickle=False)
            b=assemble(get,X[ids],tt,analog_predict(X[ids],tt,self.analog),stage);p=self.final.apply(X,t,tt,b,version=version);need(p.shape==(len(tt),70,35,4) and np.isfinite(p).all(),'final contract');return p

def metrics(p,q):
    d=np.asarray(p,float)-np.asarray(q,float);r=np.sqrt(np.mean(d*d,axis=(0,1,2)));return {'rms':r.tolist(),'normalized_rms':(r/SCALE).tolist(),'max_abs':np.max(np.abs(d),axis=(0,1,2)).tolist()}
REF_HASH={'submission_fusion41_experimental.csv': '5bb7f4ee4102ed258cbd0a89d599d188b74cb14432bfbd078f46370c664fa0bd', 'submission_init53_experimental.csv': '02f045c337e87d4d0f44c77741f9b72560f8f61cafe1d3f00ab1bce7058b88bb', 'submission_split81_tu_exploratory.csv': '90d8497b27449a2097e8ab3c50c288cd70128348f98edaf604d73f9bd0c4b36d'}
def compare_csv(pred,tt,ref,sample):
    need(ref.name in REF_HASH and sha(ref)==REF_HASH[ref.name],'historical reference hash '+str(ref))
    s=pd.read_csv(sample,dtype={'id':str});r=pd.read_csv(ref,dtype={'id':str});need(list(r)==['id']+COLS and r.id.equals(s.id),'reference IDs');ids=np.array([f'{t}_{i:02d}_{j:02d}' for t in tt for i in range(70) for j in range(35)]);need(np.array_equal(ids,s.id),'sample order');return metrics(pred,r[COLS].to_numpy().reshape(pred.shape))
def selftest():
    rng=np.random.default_rng(96);shape=(3,70,35,4);b=np.empty(shape);b[:]=[60,280,2,3];p={n:b.copy() for n in ALL+['R17']};st=[];q=assemble(lambda n:p[n],None,None,b[...,2:],lambda n,v:st.append(n));need(q.shape==shape and np.allclose(q,b) and len(st)==15,'constant graph');print('GRAPH SELFTEST OK',len(ALL),'member dependencies',len(st),'stages')
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--weights',type=Path,nargs='+');a.add_argument('--assets',type=Path);a.add_argument('--data',type=Path);a.add_argument('--references',type=Path);a.add_argument('--output',type=Path);a.add_argument('--device',default='cuda');a.add_argument('--selftest',action='store_true');a.add_argument('--preflight',action='store_true');a.add_argument('--freeze-only',action='store_true');args=a.parse_args()
    if args.selftest:selftest();sys.exit(0)
    if args.freeze_only:print(freeze(args.data,args.assets));sys.exit(0)
    chosen,issues,unverified=resolve_runs(args.weights);print(json.dumps({'found':len(chosen),'required':len(ALL),'issues':issues,'no_original_hash':unverified},indent=2),flush=True)
    if args.preflight:sys.exit(2 if issues else 0)
    need(not issues,'preflight blocked');args.output.mkdir(parents=True,exist_ok=True);data=args.data
    for f in DATA_HASH:need(sha(data/f)==DATA_HASH[f],'official data '+f)
    if not (args.assets/'fit_manifest.json').exists():freeze(data,args.assets)
    z=load(data/'test.npz');X,t=z['X'],z['times'].astype(str);tt=t[np.array([int(k[-2:])%3==0 for k in t])];stage_report={};refs={'FUSION41':'submission_fusion41_experimental.csv'}
    def stage(n,p):
        print('ASSEMBLED',n,flush=True)
        if args.references and n in refs and (args.references/refs[n]).exists():stage_report[n]=compare_csv(p,tt,args.references/refs[n],data/'sample_submission.csv')
        if n=='FUSION41':np.savez_compressed(args.output/'fresh_fusion41.npz',times=tt,pred=p)
    report={'status':'UNVERIFIED','checkpoint_count':len(chosen),'no_original_hash':unverified,'stage_metrics':stage_report}
    try:
        e=FusionEngine(args.weights,args.assets,data/'static.npz',args.device);p=e.predict(X,t,tt,'init53',stage);b=load(args.output/'fresh_fusion41.npz')['pred'];q=e.final.apply(X,t,tt,b,'split81_tu');s=pd.read_csv(data/'sample_submission.csv',dtype={'id':str});report['final_metrics']={}
        for name,v,ref in [('init53',p,'submission_init53_experimental.csv'),('split81_tu',q,'submission_split81_tu_exploratory.csv')]:
            df=pd.DataFrame(v.reshape(-1,4),columns=COLS);df.insert(0,'id',s.id);df.to_csv(args.output/f'replay_{name}.csv',index=False,float_format='%.8f',lineterminator='\r\n')
            if args.references and (args.references/ref).exists():report['final_metrics'][name]=compare_csv(v,tt,args.references/ref,data/'sample_submission.csv')
        checks=list(stage_report.values())+list(report['final_metrics'].values());ok=len(checks)==3 and all(np.max(v['normalized_rms'])<=.002 and np.all(np.array(v['max_abs'])<=np.array([.05,.03,.03,.03])) for v in checks);report['status']='HISTORICAL_PARITY_WITHIN_DIAGNOSTIC_TOLERANCE' if ok else 'REVIEW_REQUIRED';report['limits']='Not bitwise parity. Does not certify training from scratch or live API integration.'
    except Exception as ex:report.update(status='FAILED',error=repr(ex));raise
    finally:(args.output/'full_replay_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
    sys.exit(0 if ok else 2)
