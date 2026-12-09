"""NIGHT38: supervised multiscale geographic downscaling. CV does not open test.
All scaling/bias fit on training rows; inputs causal; fixed epochs + weight averaging.
"""
import argparse, hashlib, json, time, os, math, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from datetime import datetime,timedelta
SCALE=np.array([25.360,2.0652,2.6776,2.0876],np.float32)
FOLDS={6:('2024050100','2024051600'),2:('2024051600','2024060100'),1:('2024060100','2024061600'),0:('2024061600','2024070100')}
HASH={'train.npz':'f5120b7a7cf5661e8e4143a726f2d22d13905d11d878afb60c8ff5cd02444844','static.npz':'0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165','test.npz':'97894492e5caae72e45b09f0d4d8bd87e03c12e5029f33d276b353870aa5c0bd','sample_submission.csv':'507d20c815b09f253b43696dc611312355672f1552d2b313e940b32f7f0ca6a7'}
CONFIGS={
 'local_unet':dict(lane='local',kind='unet',width=40,depth=2,epochs=30,bs=12,seed=3801,loss='wind'),
 'local_dilated':dict(lane='local',kind='terrain',width=48,depth=3,epochs=30,bs=12,seed=3802,loss='joint'),
 'local_seed':dict(lane='local',kind='unet',width=48,depth=3,epochs=36,bs=12,seed=3803,loss='wind'),
 'global_unet':dict(lane='cloudA',kind='global',width=64,depth=3,epochs=36,bs=20,seed=3811,loss='wind'),
 'global_joint':dict(lane='cloudA',kind='global',width=80,depth=3,epochs=36,bs=16,seed=3812,loss='joint'),
 'global_seed':dict(lane='cloudA',kind='global',width=64,depth=4,epochs=40,bs=20,seed=3813,loss='wind'),
 'terrain_unet':dict(lane='cloudB',kind='terrain',width=64,depth=3,epochs=36,bs=20,seed=3821,loss='wind'),
 'terrain_thermo':dict(lane='cloudB',kind='terrain',width=64,depth=3,epochs=36,bs=20,seed=3822,loss='thermo'),
 'terrain_seed':dict(lane='cloudB',kind='terrain',width=80,depth=4,epochs=40,bs=16,seed=3823,loss='wind'),
}
def require(ok,msg):
 if not ok: raise RuntimeError(msg)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def verify(data,name):require(sha(data/name)==HASH[name],f'bad hash {name}')
def hours(t):return np.array([int(x[-2:]) for x in t])
def cutoff(lo):return (datetime.strptime(lo,'%Y%m%d%H')-timedelta(hours=24)).strftime('%Y%m%d%H')
def context(x,t,mu,sd):
 # Explicit timestamp lookup; no wraparound or future inputs. Missing lags fall back to current and have mask channels.
 t=t.astype(str);lookup={s:i for i,s in enumerate(t)};dates=[datetime.strptime(s,'%Y%m%d%H') for s in t]
 frames=[];masks=[]
 for lag in (-6,-3,-1,0,'init'):
  keys=[(d.replace(hour=0) if lag=='init' else d+timedelta(hours=lag)).strftime('%Y%m%d%H') for d in dates]
  ids=np.array([lookup.get(s,-1) for s in keys]);ok=ids>=0;ids=np.where(ok,ids,np.arange(len(t)))
  require(np.all(t[ids]<=t),'future context');frames.append((x[ids]-mu)/sd);masks.append(np.broadcast_to(ok[:,None,None,None],(len(t),17,13,1)))
 h=hours(t);time_features=np.stack([np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),np.sin(4*np.pi*h/24),np.cos(4*np.pi*h/24),h/23],-1).astype(np.float32)
 return np.ascontiguousarray(np.concatenate(frames+masks+[np.broadcast_to(time_features[:,None,None,:],(len(t),17,13,5))],-1).transpose(0,3,1,2),dtype=np.float32)
def geography(st):
 lat,lon=np.meshgrid(st['wrf_lats'],st['wrf_lons'],indexing='ij'); glat=st['gfs_lats'];glon=st['gfs_lons'];grid=np.stack([2*(lon-glon[0])/(glon[-1]-glon[0])-1,2*(lat-glat[0])/(glat[-1]-glat[0])-1],-1).astype(np.float32)
 d=st['dem'].astype(np.float32)/4000;dy,dx=np.gradient(d);from scipy.ndimage import gaussian_filter
 low=gaussian_filter(d,2);low2=gaussian_filter(d,6);curv=np.gradient(dy,axis=0)+np.gradient(dx,axis=1)
 static=np.stack([d,dy*10,dx*10,(d-low)*4,(d-low2)*2,curv*10,(lat-lat.mean())/np.ptp(lat)*2,(lon-lon.mean())/np.ptp(lon)*2]).astype(np.float32)
 return torch.tensor(grid)[None],torch.tensor(static)[None]
def map_coarse(x,grid):
 out=[]
 for i in range(0,len(x),128):
  z=torch.from_numpy(np.ascontiguousarray(x[i:i+128].transpose(0,3,1,2)));out.append(F.grid_sample(z,grid.expand(len(z),-1,-1,-1),align_corners=True,padding_mode='border').permute(0,2,3,1).numpy())
 return np.concatenate(out)
def train_stats(X,Y,t,mask,grid):
 x=X[mask];y=Y[mask];h=hours(t[mask]);mu=x.mean((0,1,2),dtype=np.float64).astype(np.float32);sd=np.maximum(x.std((0,1,2),dtype=np.float64),1e-3).astype(np.float32)
 coarse=map_coarse(x,grid);bias=np.stack([(y[h==j]-coarse[h==j]).mean(0,dtype=np.float64) for j in range(24)]).astype(np.float32)
 require(np.isfinite(bias).all(),'hourly bias invalid');return mu,sd,bias
class Block(nn.Module):
 def __init__(self,w,d=1):
  super().__init__();self.net=nn.Sequential(nn.GroupNorm(8,w),nn.Conv2d(w,w,3,padding=d,dilation=d,groups=w),nn.Conv2d(w,2*w,1),nn.SiLU(),nn.Conv2d(2*w,w,1));self.gain=nn.Parameter(torch.full((1,w,1,1),.1))
 def forward(self,x):return x+self.gain*self.net(x)
class Global(nn.Module):
 def __init__(self,w):
  super().__init__();self.norm=nn.LayerNorm(w);self.att=nn.MultiheadAttention(w,4,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w*2),nn.SiLU(),nn.Linear(w*2,w))
 def forward(self,x):
  b,c,h,w=x.shape;z=x.flatten(2).transpose(1,2);q=self.norm(z);z=z+self.att(q,q,q,need_weights=False)[0];z=z+self.ff(z);return z.transpose(1,2).reshape(b,c,h,w)
class Net(nn.Module):
 def __init__(self,cfg,grid,static):
  super().__init__();w=cfg['width'];depth=cfg['depth'];kind=cfg['kind'];self.register_buffer('grid',grid);self.register_buffer('static',static)
  self.coarse=nn.Sequential(nn.Conv2d(30,w,3,padding=1),*[Block(w,1+i%2) for i in range(depth)],*([Global(w),Global(w)] if kind=='global' else []))
  self.inp=nn.Conv2d(w+12,w,1);self.fine=nn.Sequential(*[Block(w,1+i%3 if kind=='terrain' else 1) for i in range(depth)])
  self.down1=nn.Conv2d(w,w,3,stride=2,padding=1);self.mid=nn.Sequential(*[Block(w,1+i%2) for i in range(depth)])
  self.down2=nn.Conv2d(w,w,3,stride=2,padding=1);self.low=nn.Sequential(*[Block(w,1+i%3) for i in range(depth+1)])
  self.up1=nn.Sequential(nn.Conv2d(2*w,w,1),Block(w));self.up2=nn.Sequential(nn.Conv2d(2*w,w,1),Block(w),Block(w,2 if kind=='terrain' else 1));self.head=nn.Conv2d(w,4,1)
  self.film=nn.Conv2d(8,2*w,1) if kind=='terrain' else None
  nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,x,base):
  z=self.coarse(x);b=x.shape[0];z=F.grid_sample(z.float(),self.grid.expand(b,-1,-1,-1),align_corners=True,padding_mode='border');st=self.static.expand(b,-1,-1,-1)
  f=self.inp(torch.cat([z,st,base],1));
  if self.film is not None:
   g,s=self.film(st).chunk(2,1);f=f*(1+.2*torch.tanh(g))+.2*s
  f=self.fine(f);m=self.mid(self.down1(f));l=self.low(self.down2(m));m=self.up1(torch.cat([m,F.interpolate(l,size=m.shape[-2:],mode='bilinear',align_corners=False)],1));f=self.up2(torch.cat([f,F.interpolate(m,size=f.shape[-2:],mode='bilinear',align_corners=False)],1));return self.head(f)
def make_inputs(X,t,mu,sd,bias,grid):
 base=map_coarse(X,grid)+bias[hours(t)];center=np.array([50,280,0,0],np.float32);unit=np.array([25,8,3,3],np.float32)
 return context(X,t,mu,sd),np.ascontiguousarray(((base-center)/unit).transpose(0,3,1,2)),base

def loss_fn(p,y,cfg):
 w={'wind':[.4,.4,1.,1.],'joint':[1.,1.,1.,1.],'thermo':[1.,1.,.35,.35]}[cfg['loss']];w=p.new_tensor(w)[None,:,None,None];r=p.float()-y.float();l=(w*r.square()).mean()
 # Encourage accuracy across spatial scales, not an extra supervised target.
 for k in (3,7):l=l+.10*(w*F.avg_pool2d(r,k,stride=k).square()).mean()
 l=l+.025*((r[:,:,1:,:]-r[:,:,:-1,:]).square().mean()+(r[:,:,:,1:]-r[:,:,:,:-1]).square().mean());return l

def infer(model,ctx,bn,base,device,bs=16):
 model.eval();out=[]
 with torch.no_grad():
  for i in range(0,len(ctx),bs):
   z=model(torch.from_numpy(ctx[i:i+bs]).to(device),torch.from_numpy(bn[i:i+bs]).to(device)).float().cpu().numpy().transpose(0,2,3,1);out.append(z*SCALE+base[i:i+bs])
 p=np.concatenate(out);p[...,0]=np.clip(p[...,0],0,100);require(np.isfinite(p).all(),'nonfinite inference');return p

def run(data,out,name,fold,device,smoke=False):
 cfg=CONFIGS[name].copy();torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);torch.set_num_threads(4);dev=torch.device(device);require(dev.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
 if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 verify(data,'train.npz');verify(data,'static.npz');z=np.load(data/'train.npz',allow_pickle=False);X,Y,t=z['X'],z['Y'],z['times'].astype(str);z.close();st=np.load(data/'static.npz',allow_pickle=False);grid,static=geography(st);st.close()
 require(np.all(t[:-1]<t[1:]) and np.isfinite(X).all() and np.isfinite(Y).all(),'bad train data');full=fold=='full';cut='FULL' if full else cutoff(FOLDS[int(fold)][0]);mask=np.ones(len(t),bool) if full else t<cut;v=np.zeros(len(t),bool) if full else (t>=FOLDS[int(fold)][0])&(t<FOLDS[int(fold)][1])&(hours(t)%3==0)
 if smoke:
  # smoke uses actual data but trains only 16 samples for one epoch; never writes production artifact.
  require(not full,'smoke must be CV');ids=np.flatnonzero(mask);mask[:]=False;mask[ids[:48]]=True;cfg['epochs']=1;cfg['bs']=4
 mu,sd,bias=train_stats(X,Y,t,mask,grid);ctx,bn,base=make_inputs(X,t,mu,sd,bias,grid);target=np.ascontiguousarray(((Y-base)/SCALE).transpose(0,3,1,2));ids=np.flatnonzero(mask);require(full or t[ids[-1]]<cut,'future label')
 model=Net(cfg,grid,static).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=1e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'],eta_min=.00015);scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda');rng=np.random.default_rng(cfg['seed']);swa=None;ns=0;losses=[];start=time.time()
 print('FIT',name,fold,'hours',len(ids),'last',t[ids[-1]],'params',sum(p.numel() for p in model.parameters()),flush=True)
 for ep in range(cfg['epochs']):
  model.train();total=0.;n=0
  for j in np.array_split(rng.permutation(ids),math.ceil(len(ids)/cfg['bs'])):
   x=torch.from_numpy(ctx[j]).to(dev);b=torch.from_numpy(bn[j]).to(dev);y=torch.from_numpy(target[j]).to(dev);opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=dev.type,dtype=torch.float16,enabled=dev.type=='cuda'):p=model(x,b);l=loss_fn(p,y,cfg)
   require(bool(torch.isfinite(l)),'nonfinite loss');scaler.scale(l).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),2.);scaler.step(opt);scaler.update();total+=float(l.detach())*len(j);n+=len(j)
  sched.step();losses.append(total/n)
  if ep+1>=max(1,math.ceil(cfg['epochs']*2/3)):
   cur={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};ns+=1
   if swa is None:swa=cur
   else:
    for k in swa:swa[k].add_((cur[k]-swa[k])/ns)
  print(f'EPOCH {ep+1}/{cfg["epochs"]} loss {losses[-1]:.6f} seconds {time.time()-start:.1f}',flush=True)
 model.load_state_dict(swa)
 if smoke:
  p=infer(model,ctx[v][:2],bn[v][:2],base[v][:2],dev);print('SMOKE OK',p.shape,flush=True);return
 out.mkdir(parents=True,exist_ok=True);ck={'config':cfg,'family':name,'state':swa,'mu':mu,'sd':sd,'bias':bias,'scale':SCALE,'train_sha256':HASH['train.npz'],'static_sha256':HASH['static.npz'],'train_last':str(t[ids[-1]]),'fold':fold};tmp=out/'model.tmp';torch.save(ck,tmp);tmp.replace(out/'model.pt')
 # test file is opened only after fixed FULL training, never in CV.
 if full:
  verify(data,'test.npz');zz=np.load(data/'test.npz',allow_pickle=False);xx,tt=zz['X'],zz['times'].astype(str);zz.close();cc,bb,ba=make_inputs(xx,tt,mu,sd,bias,grid);pred=infer(model,cc,bb,ba,dev);ev=hours(tt)%3==0;times=tt[ev];p=pred[ev];np.savez_compressed(out/'forecast_hourly.npz',times=tt,pred=pred.astype(np.float32))
 else:times=t[v];p=infer(model,ctx[v],bn[v],base[v],dev)
 np.savez_compressed(out/'compact.npz',times=times,pred=p.astype(np.float32));meta=dict(family=name,fold=fold,config=cfg,train_rows=int(mask.sum()),train_last=str(t[ids[-1]]),cutoff=cut,rows=len(times),loss=losses,elapsed_seconds=time.time()-start,files={k:sha(out/k) for k in ('model.pt','compact.npz')+ (('forecast_hourly.npz',) if full else ())})
 if not full:meta['score']=float(1-(np.sqrt(np.mean((p.astype(float)-Y[v])**2,axis=(0,1,2)))/SCALE).mean())
 (out/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8');print('COMPLETE',name,fold,meta.get('score'),flush=True)

def selftest():
 torch.set_num_threads(2);g=torch.zeros(1,70,35,2);s=torch.zeros(1,8,70,35);x=torch.randn(2,30,17,13);b=torch.randn(2,4,70,35);t=np.array(['2024050100','2024050101','2024050103']);a=np.random.default_rng(1).normal(size=(3,17,13,4)).astype(np.float32);c=context(a,t,np.zeros(4),np.ones(4));require(c.shape==(3,30,17,13),'features');a2=a.copy();a2[-1]+=100;require(np.array_equal(c[:2],context(a2,t,np.zeros(4),np.ones(4))[:2]),'future input')
 for kind in ('unet','global','terrain'):
  cfg=dict(kind=kind,width=16,depth=1,loss='wind');net=Net(cfg,g,s);p=net(x,b);require(p.shape==(2,4,70,35) and torch.count_nonzero(p)==0,'initial shape');loss_fn(p,torch.randn_like(p),cfg).backward();require(all(torch.isfinite(q.grad).all() for q in net.parameters() if q.grad is not None),'gradient')
 print('SELFTEST OK: 3 architectures, causal timestamps, forward/backward, output shape')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path);p.add_argument('--out',type=Path);p.add_argument('--family',choices=CONFIGS);p.add_argument('--fold',choices=['6','2','1','0','full']);p.add_argument('--device',default='cuda');p.add_argument('--selftest',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();selftest() if a.selftest else run(a.data,a.out,a.family,a.fold,a.device,a.smoke)
