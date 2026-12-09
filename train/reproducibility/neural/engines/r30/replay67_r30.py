"""Read-only R30 checkpoint replay and fixed FUSION02 arithmetic audit. No training, AWS or fitting."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

VARS=['RH','T','U','V']; SCALE=np.array([25.360,2.0652,2.6776,2.0876])
HASH={'test.npz':'97894492e5caae72e45b09f0d4d8bd87e03c12e5029f33d276b353870aa5c0bd','static.npz':'0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165','sample_submission.csv':'507d20c815b09f253b43696dc611312355672f1552d2b313e940b32f7f0ca6a7','submission_r17_meta_plan_selected.csv':'f348cb08438b9f0ece0966454473c6d53ff70713b087975f525ce979ba187fcd','submission_burrosmx_fusion02.csv':'aedd5f22a6f8dcc2c03ac0fb7f40d74598f7cc1e650680935ab4f5a7d1190014'}
FILES={'model.pt':1865999,'stats.npz':1031820,'args.json':1139,'result.json':1613,'test_pred.npy':31046528,'DONE':2}
R30CSV='submission_r30_ssl_multiescala_split_todas_10_full.csv'
BANDCSV='submission_r16_r17_control_banda_u10_v05_full.csv'
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def verified(p):
    require(p.is_file() and sha(p)==HASH[p.name],'original hash mismatch or missing: '+str(p));return p

def compare(p,q):
    p=np.asarray(p,dtype=np.float64);q=np.asarray(q,dtype=np.float64)
    require(p.shape==q.shape and p.shape[-1]==4 and np.isfinite(p).all() and np.isfinite(q).all(),'invalid comparison')
    d=(p-q).reshape(-1,4);r=np.sqrt(np.mean(d*d,axis=0));m=np.max(np.abs(d),axis=0)
    return {'rms':r.tolist(),'max_abs':m.tolist(),'normalized_rms':(r/SCALE).tolist()}
def blend(a,b):
    p=.9*np.asarray(a,dtype=np.float64)+.1*np.asarray(b,dtype=np.float64);p[...,0]=np.clip(p[...,0],0,100);return p

def selftest():
    a=np.ones((3,4))*10;b=np.ones_like(a)*20;assert np.allclose(blend(a,b),11)
    assert compare(blend(a,b),np.ones_like(a)*11)['max_abs']==[0]*4
    a[:,0]=99;b[:,0]=200;assert np.all(blend(a,b)[:,0]==100)
    assert compare(a,a)['rms']==[0]*4
    print('SELFTEST OK: fixed FUSION02 mixture, clipping and per-variable comparisons')

def replay(root,r30,x,t,st,c,s,model,dev):
    # R30 S3 snapshot is authoritative where present. Missing dependency modules
    # come from the local original ML tree; record their actual paths and hashes.
    import torch
    sys.path[:0]=[str(r30/'code'),str(root),str(root/'train')]
    from modelo import coarse_feats,grid,interp,hour,hour_feats
    from modelo_r8 import normalized_context,oro_feats
    from modelo_r9 import sx_feats
    from modelo_r14 import build,wind_extra
    require(c.get('full') is True and c.get('arch_r6')=='warp','unexpected FULL architecture')
    torch.set_num_threads(4)
    if dev=='cuda':
        require(torch.cuda.is_available(),'CUDA unavailable');torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    w=normalized_context(coarse_feats(x,t,c['feats']),t,c,s['mu_x'],s['sd_x']);base=s['base'][hour(t)]
    if c['base']=='interp':base=interp(x,grid(st))+base
    else:require(c['base']=='clim','unknown base')
    hi=(base-s['mu_y'])/s['sd_y']
    if c.get('oro_r8'):hi=np.concatenate([hi,(oro_feats(x,st)-s['mu_o'])/s['sd_o']],-1)
    if c.get('sx_r9'):hi=np.concatenate([hi,(sx_feats(x,st)-s['mu_s'])/s['sd_s']],-1)
    if c.get('wind_r14','none')!='none':hi=np.concatenate([hi,wind_extra(x,st,s['scale'])],-1)
    def t32(v):return torch.tensor(v,dtype=torch.float32,device=dev)
    lo=t32(w).permute(0,1,4,2,3).flatten(1,2);hh=t32(hour_feats(t,c.get('hour_onehot')));hi=t32(hi).permute(0,3,1,2);base=t32(base);sc=t32(s['scale'])
    net=build(c,st,s['static']).to(dev);net.load_state_dict(torch.load(model,map_location='cpu',weights_only=True),strict=True);net.eval();out=[];bs=int(c['predict_bs'])
    with torch.no_grad():
        for i in range(0,len(t),bs):
            sl=slice(i,i+bs);out.append((base[sl]+net(lo[sl],hh[sl],hi[sl]).float()*sc).cpu().numpy())
    p=np.concatenate(out);p[...,0]=p[...,0].clip(0,100);return p

def main(a):
    root=a.ml.resolve();r30=root/'RECOVERY66_R30';out=root/'REPLAY67';out.mkdir(exist_ok=True);data=root/'data';runs=root/'train/runs'
    report={'status':'INCOMPLETE','models':[],'errors':[],'limitations':'Archived recipe comparison and optional R30 replay only; no full R17 or INIT53 inference. Missing S3 source dependencies use local original ML files with recorded hashes. Historical rounding can differ from direct unrounded mixtures. No fitting.'}
    try:
        for n in ['test.npz','static.npz','sample_submission.csv']:verified(data/n)
        d=npz(data/'test.npz');x=d['X'];t=d['times'].astype(str);st=npz(data/'static.npz');require(x.shape==(792,17,13,4) and len(t)==792 and len(set(t))==792,'test shape')
        sample=pd.read_csv(data/'sample_submission.csv',dtype={'id':str},usecols=['id']);ids=sample.id;parts=ids.str.split('_',expand=True);ix=pd.Index(t).get_indexer(parts[0]);rr=parts[1].astype(int).to_numpy();cc=parts[2].astype(int).to_numpy();require(len(ids)==646800 and ids.is_unique and (ix>=0).all() and ((rr>=0)&(rr<70)&(cc>=0)&(cc<35)).all(),'sample alignment');ev=np.unique(ix);require(len(ev)==264 and all(int(t[i][-2:])%3==0 for i in ev),'eval alignment')
        def readcsv(p):
            v=pd.read_csv(p,dtype={'id':str});require(list(v)==['id']+VARS and v.id.equals(ids),'CSV alignment '+str(p));z=v[VARS].to_numpy(dtype=np.float64);require(np.isfinite(z).all(),'nonfinite CSV');return z
        r17=readcsv(verified(runs/'submission_r17_meta_plan_selected.csv'));f02=readcsv(verified(runs/'fusion01/submission_burrosmx_fusion02.csv'));r30csv=readcsv(r30/'submission'/R30CSV)
        pp=[];qq=[]
        for seed in (0,1):
            name=f'full_r30_ssl_split_s{seed}';dr=r30/'full_r33/runs'/name
            for fn,size in FILES.items():require((dr/fn).is_file() and (dr/fn).stat().st_size==size,'missing or different S3 size '+str(dr/fn))
            c=js(dr/'args.json');result=js(dr/'result.json');require(c.get('full') is True and c.get('seed')==seed and c.get('name')==name,'R30 cfg mismatch');require(result.get('args',c)==c,'result cfg mismatch');s=npz(dr/'stats.npz');q=np.load(dr/'test_pred.npy',allow_pickle=False);require(q.shape==(792,70,35,4) and q.dtype==np.float32 and np.isfinite(q).all(),'R30 archived prediction invalid');qq.append(q)
            row={'name':name,'status':'FILES_CHECKED','hashes':{fn:sha(dr/fn) for fn in FILES},'configuration':c};report['models'].append(row)
            if a.infer:
                try:
                    p=replay(root,r30,x,t,st,c,s,dr/'model.pt',a.device);m=compare(p[ev],q[ev]);ok=all(np.array(m['normalized_rms'])<=.002) and all(np.array(m['max_abs'])<=np.array([.05,.03,.03,.03]));row.update(status='PARITY_WITHIN_TOLERANCE' if ok else 'DIFFERENCE_REVIEW',comparison=m);pp.append(p)
                except Exception as e:row.update(status='INFERENCE_ERROR',error=str(e))
            print('R30',name,row['status'],row.get('comparison',row.get('error','')),flush=True)
        avg=(qq[0].astype(np.float64)+qq[1].astype(np.float64))*.5;raw=avg[ix,rr,cc];report['fusion02_direct_archived']=compare(blend(r17,raw),f02)
        # The old exporter used the difference of two rounded historical CSVs.
        # Only use a fixed supplied BAND reference, never estimate a blend weight.
        bandpaths=[runs/BANDCSV,runs/'fusion01'/BANDCSV,r30/'submission'/BANDCSV]
        if a.band:bandpaths.insert(0,a.band)
        band=next((p for p in bandpaths if p.is_file()),None)
        if band:
            b=readcsv(band);report['historical_band']={'path':str(band),'sha256':sha(band),'r30_submission_vs_direct':compare(blend(b,raw),r30csv)};v=(r30csv-.9*b)/.1;report['fusion02_original_csv_arithmetic']=compare(blend(r17,v),f02)
        else:report['historical_band']='NOT_LOCATED; direct raw checkpoint comparison still reported'
        if len(pp)==2:
            p=(pp[0].astype(np.float64)+pp[1].astype(np.float64))*.5;report['fusion02_replayed']=compare(blend(r17,p[ix,rr,cc]),f02)
        report['source_modules']={k:{'path':str(Path(m.__file__).resolve()),'sha256':sha(Path(m.__file__))} for k,m in sys.modules.items() if k.startswith('modelo') and getattr(m,'__file__',None)}
        report['status']='R30_AUDIT_COMPLETE' if not a.infer or all(r['status']=='PARITY_WITHIN_TOLERANCE' for r in report['models']) else 'R30_INFERENCE_REVIEW'
    except Exception as e:report['errors'].append(str(e));print('ERROR',e,flush=True)
    p=out/'replay67_report.json';p.write_text(json.dumps(report,indent=2),encoding='utf-8');print('FUSION02',json.dumps({k:v for k,v in report.items() if k.startswith('fusion02')}),flush=True);print('REPORT',p,report['status'],flush=True);return 0 if report['status']=='R30_AUDIT_COMPLETE' else 2
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ml',type=Path);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--infer',action='store_true');p.add_argument('--band',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest() if a.selftest else sys.exit(main(a))
