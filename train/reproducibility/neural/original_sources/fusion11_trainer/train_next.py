"""FUSION11 FULL and controlled TEMPORAL12 ablations. No external data."""
import argparse,json,time,random
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset,DataLoader
from train11 import Net,Res,block,sha,metric,pdtime,NORM,FOLDS
HERE=Path(__file__).resolve().parent
CONFIG={'control':(3,False,False,False),'temporal':(3,False,False,False),'att3':(3,True,False,False),'att6':(6,True,False,False),'motion6':(6,True,True,False),'wind6':(6,True,True,True)}
class AttNet(nn.Module):
 def __init__(self,rad,motion,nstat=8):
  super().__init__();self.rad=rad;self.motion=motion;w=48
  self.enc=nn.Sequential(nn.Conv3d(10 if motion else 5,w,3,padding=1),nn.GroupNorm(8,w),nn.SiLU(),nn.Conv3d(w,w,3,padding=1),nn.GroupNorm(8,w),nn.SiLU(),nn.Conv3d(w,w,3,padding=1),nn.GroupNorm(8,w),nn.SiLU())
  self.att=nn.Conv3d(w,1,1);self.pos=nn.Parameter(torch.zeros(1,1,2*rad+1,1,1));self.fuse=nn.Conv2d(2*w,w,1)
  self.dec=nn.Sequential(block(w+nstat+4+8,64),Res(64,1),Res(64,2),Res(64,4),Res(64,1),nn.Conv2d(64,4,1));nn.init.zeros_(self.dec[-1].weight);nn.init.zeros_(self.dec[-1].bias)
 def forward(self,x,base,raw,stat,clock,grid):
  valid=x[:,:,4:5];q=x
  if self.motion:
   pair=valid[:,1:]*valid[:,:-1];d=(x[:,1:,:4]-x[:,:-1,:4])*pair;d=torch.cat([torch.zeros_like(x[:,:1,:4]),d],1);pv=torch.cat([torch.zeros_like(valid[:,:1]),pair],1);q=torch.cat([x,d,pv],2)
  z=self.enc(q.transpose(1,2));logits=self.att(z)+self.pos;weights=torch.softmax(logits.float().masked_fill(valid.transpose(1,2)==0,-1e4),dim=2).to(z.dtype);z=self.fuse(torch.cat([z[:,:,self.rad],(z*weights).sum(2)],1));z=F.grid_sample(z,grid.expand(len(x),-1,-1,-1),align_corners=True,padding_mode='border');return base+self.dec(torch.cat([z,stat.expand(len(x),-1,-1,-1),base,clock[:,:,None,None].expand(-1,-1,70,35)],1))
def prepare(root,fold,rad):
 with np.load(root/'data/train.npz',allow_pickle=False) as tr:x=tr['X'];y=tr['Y'];t=tr['times'].astype(str)
 s=np.load(root/'data/static.npz',allow_pickle=False);n=len(t);full=fold=='full'
 if full:
  with np.load(root/'data/test.npz',allow_pickle=False) as te:x=np.concatenate([x,te['X']]);t=np.concatenate([t,te['times'].astype(str)])
  fit=np.arange(n);val=np.arange(n,len(t))
 else:
  lo,hi=FOLDS[int(fold)];fit=np.where(t<lo)[0];val=np.where((t>=lo)&(t<hi))[0]
 assert np.all(np.diff(t.astype('int64'))>0) and len(fit) and len(val)
 lat,lon=np.meshgrid(s['wrf_lats'],s['wrf_lons'],indexing='ij');gx=2*(lon-s['gfs_lons'][0])/(s['gfs_lons'][-1]-s['gfs_lons'][0])-1;gy=2*(lat-s['gfs_lats'][0])/(s['gfs_lats'][-1]-s['gfs_lats'][0])-1;grid=torch.tensor(np.stack([gx,gy],-1)[None],dtype=torch.float32);assert grid.abs().max()<=1.001
 raw=F.grid_sample(torch.from_numpy(x.transpose(0,3,1,2).copy()),grid.expand(len(x),-1,-1,-1),align_corners=True,padding_mode='border').numpy().transpose(0,2,3,1).copy();resid=y[fit]-raw[fit];hours=np.array([int(a[-2:]) for a in t]);glob=resid.mean(0);bias=np.stack([(resid[hours[fit]==h].sum(0)+8*glob)/(np.sum(hours[fit]==h)+8) for h in range(24)]);base=raw+bias[hours]
 xm=x[fit].mean((0,1,2));xs=x[fit].std((0,1,2)).clip(1e-5);ym=y[fit].mean((0,1,2));xn=(x-xm)/xs;dt=pdtime(t);lookup={int(k):i for i,k in enumerate(dt)};seq=np.zeros((len(t),2*rad+1,5,17,13),np.float32);fitset=set(fit.tolist())
 for a in np.r_[fit,val]:
  for j,lag in enumerate(range(-rad,rad+1)):
   b=lookup.get(int(dt[a])+lag,-1);ok=b>=0 and (a not in fitset or b in fitset);seq[a,j,:4]=(xn[b] if ok else xn[a]).transpose(2,0,1);seq[a,j,4]=float(ok)
 dem=s['dem'].astype(np.float32);dy,dx=np.gradient(dem);st=np.stack([(dem-3000)/1500,dx/350,dy/350,(dem-gaussian_filter(dem,1))/300,(dem-gaussian_filter(dem,3))/600,(dem-gaussian_filter(dem,6))/1000,gx,gy],0).astype(np.float32);clock=np.stack([f(hours*2*np.pi*k/24) for k in range(1,5) for f in [np.sin,np.cos]],1).astype(np.float32)
 ch=lambda a:torch.tensor(a.transpose(0,3,1,2).copy(),dtype=torch.float32)
 # Separate labeled training and unlabeled inference datasets: no test targets created.
 inputs=(torch.from_numpy(seq),ch((base-ym)/NORM),ch(raw),torch.from_numpy(clock));fitdata=TensorDataset(*(a[fit] for a in inputs),ch((y[fit]-ym)/NORM));valdata=TensorDataset(*(a[val] for a in inputs));return fitdata,valdata,t[val],None if full else y[val],ym,torch.tensor(st[None]),grid,dict(x_mean=xm.tolist(),x_std=xs.tolist(),y_mean=ym.tolist())
def main(a):
 root=a.root.resolve();rad,att,motion,wind=CONFIG[a.mode];full=a.fold=='full';assert not full or a.mode in ('control','temporal'),'FULL restricted to frozen recipe';device=torch.device(a.device);torch.set_num_threads(4);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 if device.type=='cuda':torch.cuda.manual_seed_all(a.seed);torch.backends.cuda.matmul.allow_tf32=True
 m=json.loads((HERE/'next_manifest.json').read_text());assert sha(HERE/'train11.py')==m['original_source_sha256'];hashes={k:sha(root/k) for k in m['datasets'] if full or not k.endswith('test.npz')};assert all(m['datasets'][k]==v for k,v in hashes.items())
 name=f'fusion11_{a.mode}_s{a.seed}_full' if full else f'temporal12_{a.mode}_s{a.seed}_f{a.fold}';d=root/'train/runs'/name;source=sha(Path(__file__));kind='test' if full else 'val';expected=dict(name=name,fold=a.fold,mode=a.mode,seed=a.seed,epochs=30,bs=8,hashes=hashes,source_sha256=source,original_sha256=m['original_source_sha256'],device=str(device),torch=torch.__version__)
 if not a.smoke and (d/'DONE').exists():
  r=json.loads((d/'result.json').read_text());assert all(r[k]==v for k,v in expected.items());p=np.load(d/(kind+'_pred.npy'),allow_pickle=False);ts=np.load(d/(kind+'_times.npy'),allow_pickle=False);assert p.shape==(len(ts),70,35,4) and np.isfinite(p).all();print('SKIP verified metadata',name);return
 if not a.smoke:d.mkdir(parents=True,exist_ok=True);assert not any(d.iterdir()),f'Partial folder: preserve/rename before retry {d}'
 fit,val,ts,y,ym,stat,grid,stats=prepare(root,a.fold,rad);stat=stat.to(device);grid=grid.to(device);model=(AttNet(rad,motion) if att else Net(a.mode,8)).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0008);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.00008);amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp);loader=DataLoader(fit,batch_size=8,shuffle=True,num_workers=0,pin_memory=amp);swa=None;n_swa=0;start=time.monotonic();w=torch.tensor([.5,.5,1.5,1.5] if wind else [1.,1.,1.,1.],device=device)
 print(name,'fit',len(fit),'val',len(val),'params',sum(p.numel() for p in model.parameters()),flush=True)
 for ep in range(30):
  model.train();losses=[]
  for step,items in enumerate(loader):
   x,b,raw,c,yt=[i.to(device,non_blocking=amp) for i in items];opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=device.type,enabled=amp):p=model(x,b,raw,stat,c,grid);loss=(((p.float()-yt).square().mean((0,2,3))+1e-8).sqrt()*w).mean()
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);scaler.step(opt);scaler.update();losses.append(loss.item())
   if a.smoke and step==1:break
  sched.step();print('epoch',ep+1,'loss',round(float(np.mean(losses)),6),'elapsed',round(time.monotonic()-start,1),flush=True)
  if a.smoke:
   model.eval()
   with torch.no_grad():
    xx,bb,rr,cc=[i.to(device) for i in next(iter(DataLoader(val,batch_size=2)))];q=model(xx,bb,rr,stat,cc,grid)
   assert q.shape==(2,4,70,35) and torch.isfinite(q).all();print('SMOKE OK',name,tuple(q.shape));return
  if ep>=25:
   state={k:v.detach().cpu().float().clone() for k,v in model.state_dict().items()};n_swa+=1
   if swa is None:swa=state
   else:
    for k in swa:swa[k]+=(state[k]-swa[k])/n_swa
 model.load_state_dict(swa);model.eval();pred=[]
 with torch.no_grad():
  for x,b,raw,c in DataLoader(val,batch_size=8):pred.append(model(x.to(device),b.to(device),raw.to(device),stat,c.to(device),grid).float().cpu().numpy().transpose(0,2,3,1)*NORM+ym)
 p=np.concatenate(pred);p[...,0]=p[...,0].clip(0,100);assert p.shape==(len(ts),70,35,4) and np.isfinite(p).all();r=dict(expected,minutes=(time.monotonic()-start)/60,stats=stats,params=sum(p.numel() for p in model.parameters()))
 if not full:
  mask=np.array([int(a[-2:])%3==0 for a in ts]);r['score'],r['rmse']=metric(p[mask],y[mask])
 np.save(d/(kind+'_pred.npy'),p.astype('float32'),allow_pickle=False);np.save(d/(kind+'_times.npy'),ts,allow_pickle=False);torch.save(model.state_dict(),d/'model.pt');(d/'result.json').write_text(json.dumps(r,indent=2));(d/'DONE').write_text('OK');print('DONE',json.dumps(r),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=CONFIG,required=True);p.add_argument('--fold',choices=['0','1','full'],required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--smoke',action='store_true');main(p.parse_args())
