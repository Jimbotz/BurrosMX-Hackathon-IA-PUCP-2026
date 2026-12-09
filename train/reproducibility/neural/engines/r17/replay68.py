"""R17 archived-weight inference, no training or AWS. Forecast engine accepts arbitrary GFS arrays."""
import argparse, gc, importlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'train'))
from replay64_r17_recipe import sha,verify,require,hour,regimes,combine,Selected
from modelo import coarse_feats,windows,hour_feats,grid,interp
SCALE=np.array([25.360,2.0652,2.6776,2.0876]); MAX=np.array([.05,.03,.03,.03])
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def check_sources():
    for f,h in js(H/'source_manifest.json').items():require(sha(H/f)==h,'source mismatch '+f)
def family(c):
    if c.get('kind') in ('ridge','boost'):return 'cpu_r3_physics' if c.get('physics') else 'cpu_noche'
    if 'wind_r14' in c:return 'modelo_r14'
    if 'deep_r12' in c:return 'modelo_r12'
    if 'sx_r9' in c:return 'modelo_r9'
    if 'oro_r8' in c:return 'modelo_r8'
    if c.get('arch_r6'):return 'modelo_r6'
    if c.get('arch_r4'):return 'modelo_r4'
    return 'modelo_noche'
def predict_member(d,X,t,st,ids,dev,c=None):
    """Use whole supplied forecast for feature context; return only requested indices."""
    c=js(d/'args.json') if c is None else c; fam=family(c);mod=importlib.import_module(fam);ids=np.asarray(ids,dtype=int)
    if fam.startswith('cpu_'):
        p=mod.predict_saved(d,X,t,st,threads=4,indices=ids)
    else:
        s=npz(d/'stats.npz'); C=coarse_feats(X,t,c['feats'])
        if c.get('arch_r6'):
            from modelo_r6 import normalized_context
            W=normalized_context(C,t,c,s['mu_x'],s['sd_x'])
        else:W=(windows(C,t,c['lags'],c.get('init'))-s['mu_x'])/s['sd_x']
        base=s['base'][hour(t)]
        if c['base']=='interp':
            q=interp(X,grid(st))
            if c.get('dewpoint'):
                from modelo_r3 import to_dew
                q=to_dew(q)
            base=q+base
        else:require(c['base']=='clim','unsupported base')
        hi=(base-s['mu_y'])/s['sd_y']
        if c.get('oro_r8'):
            from modelo_r8 import oro_feats
            hi=np.concatenate([hi,(oro_feats(X,st)-s['mu_o'])/s['sd_o']],-1)
        if c.get('sx_r9'):
            from modelo_r9 import sx_feats
            hi=np.concatenate([hi,(sx_feats(X,st)-s['mu_s'])/s['sd_s']],-1)
        if c.get('wind_r14','none')!='none':
            from modelo_r14 import wind_extra
            hi=np.concatenate([hi,wind_extra(X,st,s['scale'])],-1)
        hh=hour_feats(t,c.get('hour_onehot'));bs=int(c.get('predict_bs',8)); require(bs>0,'batch')
        net=mod.build(c,st,s['static']).to(dev);net.load_state_dict(torch.load(d/'model.pt',map_location='cpu',weights_only=True),strict=True);net.eval()
        def t32(a):return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32,device=dev)
        sc=t32(s['scale']);out=np.empty((len(ids),70,35,4),np.float32)
        # Preserve the original batch boundaries, even in the small sample audit.
        with torch.no_grad():
            for k in np.unique(ids//bs):
                i=int(k)*bs; sl=slice(i,min(i+bs,len(t)));lo=t32(W[sl]).permute(0,1,4,2,3).flatten(1,2); h=t32(hi[sl]).permute(0,3,1,2)
                q=(t32(base[sl])+net(lo,t32(hh[sl]),h).float()*sc).cpu().numpy()
                ix=np.flatnonzero(ids//bs==k);out[ix]=q[ids[ix]-i]
        del net
        p=out
        if c.get('dewpoint'):
            from modelo_r3 import from_dew
            p=from_dew(p)
    p=np.asarray(p,np.float32);p[...,0]=p[...,0].clip(0,100);require(p.shape==(len(ids),70,35,4) and np.isfinite(p).all(),'invalid output');return p

def stats(p,q):
    d=p.astype(np.float64)-q.astype(np.float64);r=np.sqrt(np.mean(d*d,axis=(0,1,2)));m=np.max(np.abs(d),axis=(0,1,2));return {'rms':r.tolist(),'max_abs':m.tolist(),'normalized_rms':(r/SCALE).tolist()}
def accepted(s):return bool(np.all(np.array(s['normalized_rms'])<=.002) and np.all(np.array(s['max_abs'])<=MAX))
def init_device(dev):
    torch.set_num_threads(4)
    if dev=='cuda':require(torch.cuda.is_available(),'CUDA unavailable');torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True

def run(a):
    check_sources();init_device(a.device);root=a.ml.resolve();out=root/'REPLAY68';out.mkdir(exist_ok=True);runs=root/'train/runs';data=root/'data'
    for n in ('test.npz','static.npz'):verify(data/n)
    d=npz(data/'test.npz');X=d['X'];t=d['times'].astype(str);st=npz(data/'static.npz');ev=np.flatnonzero(hour(t)%3==0);require(X.shape==(792,17,13,4) and len(ev)==264,'test shape')
    ids=ev if a.full else ev[np.r_[0:8,128:136,256:264]];mode='full' if a.full else 'sample';folder=out/mode;folder.mkdir(exist_ok=True)
    plan=js(H/'r17_meta_plan.json');m=plan['candidates']['selected'];names=m['members'];configs=js(H/'configs.json');refs=js(H/'references.json');require(set(names)==set(configs)==set(refs) and len(names)==135,'member inventory')
    rows=[];preds=[];original=[];started=time.monotonic();source_hash=sha(H/'source_manifest.json');engine_hash=sha(Path(__file__));reportpath=out/('replay68_'+mode+'_report.json')
    for i,n in enumerate(names):
        dr=runs/('full_'+n.removeprefix('full_'));row={'name':n,'family':family(configs[n])};start=time.monotonic()
        try:
            c=js(dr/'args.json');require(c==configs[n] and c.get('full') is True,'configuration differs from archived original')
            files=['args.json','stats.npz','test_pred.npy']+(['boost_'+str(j)+'.txt' for j in range(4)] if c.get('kind')=='boost' else [] if c.get('kind')=='ridge' else ['model.pt'])
            hs={f:sha(dr/f) for f in files};require(hs['test_pred.npy']==refs[n],'prediction reference changed')
            sig={'hashes':hs,'source_hash':source_hash,'engine_hash':engine_hash,'device':a.device,'torch':torch.__version__,'times':t[ids].tolist()};meta=folder/(n+'.json');arr=folder/(n+'.npy')
            q=np.load(dr/'test_pred.npy',mmap_mode='r',allow_pickle=False);require(q.shape==(792,70,35,4) and q.dtype==np.float32,'reference shape')
            reused=False
            if meta.is_file() and arr.is_file():
                old=js(meta)
                if old.get('signature')==sig and old.get('prediction_sha256')==sha(arr):p=np.load(arr,allow_pickle=False);reused=True
            if not reused:p=predict_member(dr,X,t,st,ids,a.device,c)
            s=stats(p,q[ids]);ok=accepted(s);row.update(s,status='PARITY_WITHIN_TOLERANCE' if ok else 'DIFFERENCE_REVIEW',reused=reused,hashes=hs)
            if ok:
                if not reused:np.save(arr,p,allow_pickle=False);meta.write_text(json.dumps({'signature':sig,'prediction_sha256':sha(arr)},indent=2))
                preds.append(np.load(arr,mmap_mode='r',allow_pickle=False));original.append(Selected(q,ids))
        except Exception as e:row.update(status='ERROR',error=str(e))
        row['seconds']=round(time.monotonic()-start,3);rows.append(row);print('REPLAY68',i+1,'/135',n,row['status'],row.get('error',row.get('normalized_rms')),flush=True)
        if a.device=='cuda':torch.cuda.empty_cache()
        gc.collect()
        # Keep a usable report even if interrupted.
        reportpath.write_text(json.dumps({'status':'RUNNING','mode':mode,'rows':rows,'total':135,'passed':sum(r['status']=='PARITY_WITHIN_TOLERANCE' for r in rows)},indent=2))
    passed=sum(r['status']=='PARITY_WITHIN_TOLERANCE' for r in rows);report={'status':'MEMBER_REVIEW','mode':mode,'hours':len(ids),'total':135,'passed':passed,'rows':rows,'seconds':time.monotonic()-started,'limitations':'Historical inference only, not INIT53 or live forecast. FP32 fixed recipe; tolerances per member normalized RMS .002 and absolute [.05,.03,.03,.03].'}
    if passed==135:
        z=np.digitize(st['dem'],[1000,3000]);reg=regimes(X,float(plan['threshold']))[ids];w=np.array(m['weights'],float);b=np.array(m['bias'],float);p=combine(preds,t[ids],reg,z,w,b);q=combine(original,t[ids],reg,z,w,b);report['ensemble']=stats(p,q);report['status']='R17_'+mode.upper()+'_PARITY' if accepted(report['ensemble']) else 'ENSEMBLE_REVIEW';np.savez_compressed(out/('r17_'+mode+'.npz'),times=t[ids],pred=p)
    reportpath.write_text(json.dumps(report,indent=2));print('REPORT',reportpath,passed,'/135',report['status'],flush=True);return 0 if report['status'].endswith('_PARITY') else 2

def selftest():
    check_sources();configs=js(H/'configs.json');counts={}
    for c in configs.values():
        f=family(c);importlib.import_module(f);counts[f]=counts.get(f,0)+1
    require(sum(counts.values())==135,'wrong count');require(accepted(stats(np.zeros((1,70,35,4)),np.zeros((1,70,35,4)))),'metric');print('SELFTEST OK: 135 original configurations; imports; metrics; families',counts)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ml',type=Path);ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');ap.add_argument('--full',action='store_true');ap.add_argument('--selftest',action='store_true');a=ap.parse_args();selftest() if a.selftest else sys.exit(run(a))
