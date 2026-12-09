"""Recover original specialist trainers by exact hash; replay NIGHT38 local_seed from weights.
Never uses archived predictions as inference inputs. Does not train or upload.
"""
import argparse, hashlib, json, os, zipfile, shutil
from pathlib import Path
import numpy as np
import torch
import train38 as tr
H=Path(__file__).resolve().parent
WANTED={
 'fusion11_trainer':'7a783abdf351759e18114bfc6e693d76ac702e311afc469da308e2e01336ca88',
 'fusion12_trainer':'66cdc9c702c1b657dc38f0d70c297b4acdfaaa3907b4badce6e838c382d40ae7',
 'original_trainer':'ef77960138bc6776551e412112b5f87fada2c77456878c859991f411a6301291'}
CK='633789d2f1cdba20eaa0f28e15633f829265e4a3cb1150a9d0c885c5b6315305'
SKIP={'.git','.venv','node_modules','__pycache__','s3_cache'}
def digest(b):return hashlib.sha256(b).hexdigest()
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def source_search(roots,out):
 hits={}; errors=[]; count=0; seen=set(); sizes=2*1024*1024
 def accept(raw,origin,name):
  nonlocal count
  count+=1
  for mode,b in [('raw',raw),('lf',raw.replace(b'\r\n',b'\n'))]:
   h=digest(b)
   for k,v in WANTED.items():
    if h==v and k not in hits:
     p=out/'original_sources'/k/Path(name).name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
     hits[k]={'path':p.relative_to(out).as_posix(),'origin':origin,'sha256':h,'mode':mode};print('FOUND',k,origin,flush=True)
 for root in roots:
  if not root.exists():continue
  for directory,dirs,files in os.walk(root):
   dirs[:]=[d for d in dirs if d.lower() not in SKIP and not (Path(directory)/d).resolve().is_relative_to(out.resolve())]
   for n in files:
    p=Path(directory)/n
    if p.suffix.lower() not in {'.py','.zip'}:continue
    key=str(p.resolve()).lower()
    if key in seen:continue
    seen.add(key)
    try:
     if p.suffix.lower()=='.py':
      if p.stat().st_size<=sizes:accept(p.read_bytes(),str(p),p.name)
     else:
      with zipfile.ZipFile(p) as z:
       for i in z.infolist():
        if i.filename.lower().endswith('.py') and i.file_size<=sizes and not any(x.lower() in SKIP for x in Path(i.filename).parts):accept(z.read(i),str(p)+'::'+i.filename,Path(i.filename).name)
    except (OSError,ValueError,RuntimeError,zipfile.BadZipFile) as e:errors.append({'path':str(p),'error':str(e)})
 return {'found':hits,'missing':[k for k in WANTED if k not in hits],'source_files_examined':count,'errors':errors}
def load_seed(path):
 need(tr.sha(path)==CK,'local_seed checkpoint SHA mismatch')
 # Allow only NumPy array reconstruction and dtype classes, never unrestricted pickle.
 try: reconstruct=np._core.multiarray._reconstruct
 except AttributeError: reconstruct=np.core.multiarray._reconstruct
 safe=[reconstruct,np.ndarray,np.dtype,type(np.dtype('float32')),type(np.dtype('float64'))]
 with torch.serialization.safe_globals(safe):
  return torch.load(path,map_location='cpu',weights_only=True)
def replay_seed(data,run,device,out):
 p=run/'model.pt';manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8-sig'))
 need(manifest['files']['model.pt']==CK,'manifest mismatch')
 for f in ('test.npz','static.npz'):tr.verify(data,f)
 ck=load_seed(p);need(ck['family']=='local_seed' and ck['fold']=='full' and ck['config']==manifest['config'],'checkpoint identity');need(ck['train_sha256']==tr.HASH['train.npz'] and ck['static_sha256']==tr.HASH['static.npz'],'training provenance')
 need(np.array_equal(ck['scale'],tr.SCALE),'scale mismatch')
 for k,shape in [('mu',(4,)),('sd',(4,)),('bias',(24,70,35,4))]:need(ck[k].shape==shape and np.isfinite(ck[k]).all(),f'bad {k}')
 need((ck['sd']>0).all(),'bad std')
 with np.load(data/'static.npz',allow_pickle=False) as st:grid,static=tr.geography(st)
 with np.load(data/'test.npz',allow_pickle=False) as z:X,t=z['X'],z['times'].astype(str)
 model=tr.Net(ck['config'],grid,static);model.load_state_dict(ck['state'],strict=True);model.to(device)
 ctx,bn,base=tr.make_inputs(X,t,ck['mu'],ck['sd'],ck['bias'],grid);pred=tr.infer(model,ctx,bn,base,device);ev=tr.hours(t)%3==0
 # Reference is opened only AFTER inference; used exclusively for comparison.
 ref=run/'compact.npz';need(tr.sha(ref)==manifest['files']['compact.npz'],'reference hash mismatch')
 with np.load(ref,allow_pickle=False) as z:need(np.array_equal(z['times'].astype(str),t[ev]),'times mismatch');y=z['pred'].astype(np.float64)
 delta=pred[ev].astype(np.float64)-y;rms=np.sqrt(np.mean(delta**2,axis=(0,1,2)));nrms=rms/tr.SCALE
 np.savez_compressed(out/'local_seed_normalizers.npz',mu=ck['mu'],sd=ck['sd'],bias=ck['bias'],scale=ck['scale'])
 return {'status':'REPLAY_CHECKED','device':str(device),'rows':int(ev.sum()),'parameters':sum(v.numel() for v in model.parameters()),'checkpoint_sha256':CK,'reference_sha256':tr.sha(ref),'rms':rms.tolist(),'normalized_rms':nrms.tolist(),'max_abs':np.max(np.abs(delta),axis=(0,1,2)).tolist(),'within_diagnostic_tolerance':bool(np.max(nrms)<1e-3),'tolerance_normalized_rms':.001,'limitation':'Only NIGHT38 local_seed, not complete FUSION41.'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--ml',type=Path,required=True);p.add_argument('--root',type=Path,action='append',default=[]);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
 report={'sources':{},'local_seed':{},'limitations':'No end-to-end FUSION41 replay, no new training.'}
 run=a.ml/'night38/runs/20261207T060121Z/local/local_seed_full'
 try:
  report['local_seed']=replay_seed(a.ml/'data',run,torch.device(a.device),a.out)
 except Exception as e:report['local_seed']={'status':'FAILED','error':str(e)}
 print('LOCAL SEED',json.dumps(report['local_seed']),flush=True)
 report['sources']=source_search([a.ml,*a.root],a.out);print('SOURCES',json.dumps(report['sources']['missing']),flush=True)
 f=a.out/'closure94_report.json';f.write_text(json.dumps(report,indent=2),encoding='utf8')
 with zipfile.ZipFile(a.out/'CLOSURE94_REPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
  z.write(f,f.name)
  for p in (a.out/'original_sources').rglob('*.py'):z.write(p,p.relative_to(a.out))
  p=a.out/'local_seed_normalizers.npz'
  if p.exists() and report['local_seed']['status']=='REPLAY_CHECKED':z.write(p,p.name)
 print('REPORT',a.out/'CLOSURE94_REPORT.zip',flush=True)
if __name__=='__main__':main()
