"""NIGHT39: existing audited Warp/dual supervised trainers, extended training."""
import argparse, hashlib, json, os, sys, time, shutil, subprocess
from pathlib import Path
from datetime import datetime,timedelta
import numpy as np
H=Path(__file__).resolve().parent
SCALE=np.array([25.360,2.0652,2.6776,2.0876],np.float32)
FOLDS={6:('2024050100','2024051600'),2:('2024051600','2024060100'),1:('2024060100','2024061600'),0:('2024061600','2024070100')}
HASH={'train.npz':'f5120b7a7cf5661e8e4143a726f2d22d13905d11d878afb60c8ff5cd02444844','static.npz':'0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165','test.npz':'97894492e5caae72e45b09f0d4d8bd87e03c12e5029f33d276b353870aa5c0bd','sample_submission.csv':'507d20c815b09f253b43696dc611312355672f1552d2b313e940b32f7f0ca6a7'}

CONFIGS={
 'warp128_long':dict(lane='local',width=128,epochs=70,seed=39,loss='wind',extra=[]),
 'warp128_recent':dict(lane='local',width=128,epochs=65,seed=39,loss='wind',extra=['--robust_r17','recent']),
 'warp96_grad':dict(lane='local',width=96,epochs=65,seed=40,loss='wind',extra=['--grad24','.15','--speed_r17','.10']),
 'oro192_long':dict(lane='cloudA',width=192,epochs=70,seed=39,loss='wind',extra=['--oro_r8','--terrain_r8']),
 'oro192_recent':dict(lane='cloudA',width=192,epochs=65,seed=39,loss='wind',extra=['--oro_r8','--terrain_r8','--robust_r17','recent']),
 'oro192_ridge':dict(lane='cloudA',width=192,epochs=65,seed=40,loss='wind',extra=['--oro_r8','--terrain_r8','--base24','ridgeall']),
 'warp256_long':dict(lane='cloudB',width=256,epochs=65,seed=39,loss='wind',extra=[]),
 'flat192_long':dict(lane='cloudB',width=192,epochs=70,seed=39,loss='wind',extra=['--deep_r12','flat','--depth_r12','6','--grad24','.15']),
 'warp192_recent_joint':dict(lane='cloudB',width=192,epochs=65,seed=40,loss='joint',extra=['--robust_r17','recent']),
}
# Fixed reserve queue, defined before any validation results are available.
CORE_NAMES=tuple(CONFIGS)
for repeat,seed_base in ((1,3900),(2,3910)):
 for name in CORE_NAMES:
  cfg=CONFIGS[name]
  CONFIGS[f'{name}_rep{repeat}']=dict(cfg,seed=seed_base+cfg['seed']-38,extra=list(cfg['extra']))
ARTIFACTS={'model.pt','stats.npz','args.json','result.json','compact.npz'}
def require(ok,msg):
 if not ok: raise RuntimeError(msg)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def verify(data,name):require(sha(data/name)==HASH[name],f'bad hash {name}')
def cutoff(lo):return (datetime.strptime(lo,'%Y%m%d%H')-timedelta(hours=24)).strftime('%Y%m%d%H')
def setup(data,full=False):
 m=json.loads((H/'source_manifest.json').read_text())
 for f,d in m['sources'].items():require(hashlib.sha256((H/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==d,'source hash '+f)
 (H/'data').mkdir(exist_ok=True)
 for f in ('train.npz','static.npz')+(('test.npz',) if full else ()):
  verify(data,f);p=H/'data'/f
  if not p.exists():
   try:os.link(data/f,p)
   except OSError:shutil.copy2(data/f,p)
  verify(H/'data',f)
def command(name,fold,device='cuda'):
 c=CONFIGS[name];full=fold=='full';n='night39_'+name+'_'+fold
 trainer=H/'train'/('exp_night08_full.py' if full else 'exp_data05.py')
 return [sys.executable,'-u',str(trainer),'--name',n,'--base','interp','--bias_days','14','--lags','-3','-2','-1','0','1','2','3','--feats','vap','daily','wind','--loss','metric','--amp','--static_plus','--init','--hour_onehot','--arch_r6','warp','--width',str(c['width']),'--epochs',str(c['epochs']),'--swa_from',str(c['epochs']-19),'--lr','.0009','--data01','dual','--seed',str(c['seed']),'--bs','8','--predict_bs','8','--threads','4','--device',device,'--wd','.0008','--ssl_epochs','8','--scale_heads','--msloss_r10','.2','--vw',*(['0','0','1','1'] if c['loss']=='wind' else ['1','1','1','1']),*c['extra'],*(['--full'] if full else ['--fold',fold])]
def run(data,out,name,fold,device,deadline):
 start=time.time();full=fold=='full';setup(data,full);cmd=command(name,fold,device);src=H/'train/runs'/('night39_'+name+'_'+fold)
 # Existing trainer resumes only when args are exactly identical. Outer runner reserves extra time.
 if not (src/'DONE').exists():subprocess.run(cmd,cwd=H,check=True,timeout=max(1,deadline-time.time()))
 cfg=json.loads((src/'args.json').read_text());res=json.loads((src/'result.json').read_text());c=CONFIGS[name]
 require(cfg==res['args'] and cfg['name']==src.name and cfg['epochs']==c['epochs'] and cfg['seed']==c['seed'] and cfg['width']==c['width'] and cfg['full']==full and res['protocol']==('full' if full else 'forward') and not cfg['legacy'] and cfg['vw']==([0,0,1,1] if c['loss']=='wind' else [1,1,1,1]),'trainer provenance')
 with np.load(data/'train.npz',allow_pickle=False) as z:t=z['times'].astype(str)
 cut='FULL' if full else cutoff(FOLDS[int(fold)][0]);mask=np.ones(len(t),bool) if full else t<cut
 if full:
  with np.load(data/'test.npz',allow_pickle=False) as z:tt=z['times'].astype(str)
 else:
  lo,hi=FOLDS[int(fold)];tt=t[(t>=lo)&(t<hi)];require(cfg['fold']==int(fold),'fold mismatch')
 k='test' if full else 'val';p=np.load(src/(k+'_pred.npy'),allow_pickle=False);ts=np.load(src/(k+'_times.npy'),allow_pickle=False).astype(str)
 require(np.array_equal(ts,tt) and p.shape==(len(tt),70,35,4) and np.isfinite(p).all(),'prediction contract')
 ev=np.array([int(x[-2:])%3==0 for x in tt]);out.mkdir(parents=True,exist_ok=True)
 for fn in ('model.pt','stats.npz','args.json','result.json'):shutil.copy2(src/fn,out/fn)
 np.savez_compressed(out/'compact.npz',times=tt[ev],pred=p[ev].astype(np.float32))
 if full:np.savez_compressed(out/'forecast_hourly.npz',times=tt,pred=p.astype(np.float32))
 files=ARTIFACTS|({'forecast_hourly.npz'} if full else set());meta=dict(family=name,fold=fold,config=c,cutoff=cut,train_last=str(t[mask][-1]),train_rows=int(mask.sum()),rows=int(ev.sum()),score=res.get('val'),elapsed_seconds=time.time()-start,files={fn:sha(out/fn) for fn in sorted(files)})
 (out/'manifest.json').write_text(json.dumps(meta,indent=2));print('COMPLETE',name,fold,meta['score'],flush=True)
def selftest():
 import torch
 m=json.loads((H/'source_manifest.json').read_text())
 for f,d in m['sources'].items():require(hashlib.sha256((H/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==d,'source hash '+f)
 for c in CONFIGS:
  for f in ('1','0','6','2','full'):
   cmd=command(c,f);require('--legacy' not in cmd and '--swa_from' in cmd and ('--full' in cmd)==(f=='full'),'command contract')
 require(len(CONFIGS)==27 and all(sum(v['lane']==lane for v in CONFIGS.values())==9 for lane in ('local','cloudA','cloudB')),'reserve plan')
 # Explicit UTF-8 for redirected child output on Windows, including --help.
 for trainer in ('exp_data05.py','exp_night08_full.py'):subprocess.run([sys.executable,'-X','utf8',str(H/'train'/trainer),'--help'],stdout=subprocess.DEVNULL,check=True,env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
 print(f'SELFTEST OK: source hashes, both trainer imports, {len(CONFIGS)*5} task commands (45 core + 90 reserve)')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path);p.add_argument('--out',type=Path);p.add_argument('--family',choices=CONFIGS);p.add_argument('--fold',choices=['1','0','6','2','full']);p.add_argument('--device',default='cuda');p.add_argument('--deadline',type=int);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest() if a.selftest else run(a.data,a.out,a.family,a.fold,a.device,a.deadline)
