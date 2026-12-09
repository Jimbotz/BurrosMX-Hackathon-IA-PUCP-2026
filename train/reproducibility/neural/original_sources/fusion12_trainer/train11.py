"""Independent forward CV pilot: shared terrain decoder, 2D vs 3D time encoder, physical features.
No full/test training; no test labels; fixed epochs. Run with --smoke for 2 steps.
"""
import argparse,hashlib,json,os,time,random
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,TensorDataset
HERE=Path(__file__).resolve().parent
NORM=np.array([25.360,2.0652,2.6776,2.0876],np.float32)
FOLDS={1:('2024060100','2024061600'),0:('2024061600','2024070100')}
VAR=['RH','T','U','V']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def metric(p,y):
 rm=np.sqrt(np.mean((p.astype(np.float64)-y)**2,axis=(0,1,2)));return float(1-np.mean(rm/NORM)),dict(zip(VAR,map(float,rm)))
def block(a,b,d=1):return nn.Sequential(nn.Conv2d(a,b,3,padding=d,dilation=d),nn.GroupNorm(8,b),nn.SiLU())
class Res(nn.Module):
 def __init__(self,w,d):super().__init__();self.m=nn.Sequential(block(w,w,d),nn.Conv2d(w,w,3,padding=1),nn.GroupNorm(8,w))
 def forward(self,x):return F.silu(x+self.m(x))
class Net(nn.Module):
 def __init__(self,mode,nstat,width=64):
  super().__init__();self.mode=mode;w=48
  if mode=='control':self.enc=nn.Sequential(block(7*5,w),Res(w,1),Res(w,2),Res(w,1))
  else:
   self.enc=nn.Sequential(nn.Conv3d(5,w,(3,3,3),padding=1),nn.GroupNorm(8,w),nn.SiLU(),nn.Conv3d(w,w,(3,3,3),padding=1),nn.GroupNorm(8,w),nn.SiLU(),nn.Conv3d(w,w,(3,3,3),padding=1),nn.GroupNorm(8,w),nn.SiLU())
  self.dec=nn.Sequential(block(w+nstat+4+8+(6 if mode=='physics' else 0),width),Res(width,1),Res(width,2),Res(width,4),Res(width,1),nn.Conv2d(width,4,1));nn.init.zeros_(self.dec[-1].weight);nn.init.zeros_(self.dec[-1].bias)
 def forward(self,x,base,raw,stat,clock,grid):
  if self.mode=='control':z=self.enc(x.flatten(1,2))
  else:z=self.enc(x.transpose(1,2))[:,:,3]
  z=F.grid_sample(z,grid.expand(len(x),-1,-1,-1),align_corners=True,padding_mode='border');st=stat.expand(len(x),-1,-1,-1);cl=clock[:,:,None,None].expand(-1,-1,70,35);parts=[z,st,base,cl]
  if self.mode=='physics':
   u,v=raw[:,2:3],raw[:,3:4];dx,dy=st[:,1:2],st[:,2:3];speed=torch.sqrt(u*u+v*v+1e-5);parts.append(torch.cat([u*dx/5,v*dy/5,(u*dx+v*dy)/5,(u*dy-v*dx)/5,speed/5,st[:,0:1]*speed/5],1))
  return base+self.dec(torch.cat(parts,1))
def prepare(root,fold):
 tr=np.load(root/'data/train.npz',allow_pickle=False);s=np.load(root/'data/static.npz',allow_pickle=False);x=tr['X'];y=tr['Y'];t=tr['times'].astype(str);lo,hi=FOLDS[fold];fit=np.where(t<lo)[0];val=np.where((t>=lo)&(t<hi))[0];assert len(fit)>0 and len(val)>0 and np.all(np.diff(t.astype('int64'))>0)
 # exact coordinates: GFS north->south; WRF south->north; use the actual axes, not image resize
 lat,lon=np.meshgrid(s['wrf_lats'],s['wrf_lons'],indexing='ij');gx=2*(lon-s['gfs_lons'][0])/(s['gfs_lons'][-1]-s['gfs_lons'][0])-1;gy=2*(lat-s['gfs_lats'][0])/(s['gfs_lats'][-1]-s['gfs_lats'][0])-1;grid=torch.tensor(np.stack([gx,gy],-1)[None],dtype=torch.float32);assert grid.abs().max()<=1.001
 raw=F.grid_sample(torch.from_numpy(x.transpose(0,3,1,2).copy()),grid.expand(len(x),-1,-1,-1),align_corners=True,padding_mode='border').numpy();raw=raw.transpose(0,2,3,1).copy();resid=y[fit]-raw[fit];hours=np.array([int(a[-2:]) for a in t]);glob=resid.mean(0);bias=np.stack([(resid[hours[fit]==h].sum(0)+8*glob)/(np.sum(hours[fit]==h)+8) for h in range(24)]);base=raw+bias[hours]
 xm=x[fit].mean((0,1,2));xs=x[fit].std((0,1,2)).clip(1e-5);ym=y[fit].mean((0,1,2));xn=(x-xm)/xs
 # train contexts restricted to fit; validation may use supplied GFS covariates across calendar boundaries, no Y
 dt=pdtime(t);lookup={int(k):i for i,k in enumerate(dt)};seq=np.zeros((len(t),7,5,17,13),np.float32)
 for a in np.r_[fit,val]:
  for j,lag in enumerate(range(-3,4)):
   b=lookup.get(int(dt[a])+lag,-1);ok=b>=0 and (a not in fit_set_cache(fit) or b<=fit[-1]);seq[a,j,:4]=(xn[b] if ok else xn[a]).transpose(2,0,1);seq[a,j,4]=float(ok)
 dem=s['dem'].astype(np.float32);dy,dx=np.gradient(dem);st=np.stack([(dem-3000)/1500,dx/350,dy/350,(dem-gaussian_filter(dem,1))/300,(dem-gaussian_filter(dem,3))/600,(dem-gaussian_filter(dem,6))/1000, gx,gy],0).astype(np.float32)
 # eight calendar channels: four harmonics of hour, no fitted test statistics
 clock=np.stack([f(hours*2*np.pi*k/24) for k in range(1,5) for f in [np.sin,np.cos]],1).astype(np.float32)
 ch=lambda a:torch.tensor(a.transpose(0,3,1,2).copy(),dtype=torch.float32)
 data=TensorDataset(torch.from_numpy(seq),ch((base-ym)/NORM),ch(raw),torch.from_numpy(clock),ch((y-ym)/NORM));return data,fit,val,t,y,ym,torch.tensor(st[None]),grid,dict(x_mean=xm.tolist(),x_std=xs.tolist(),y_mean=ym.tolist())
# Convert hourly strings without naive integer arithmetic across days/months.
def pdtime(t):return np.array([np.datetime64(a[:4]+'-'+a[4:6]+'-'+a[6:8]+'T'+a[8:10],'h').astype('int64') for a in t])
_fit_cache={}
def fit_set_cache(fit):
 key=(int(fit[0]),int(fit[-1]),len(fit));return _fit_cache.setdefault(key,set(fit.tolist())) if key not in _fit_cache else _fit_cache[key]
def train(args):
 root=args.root;device=torch.device(args.device);torch.set_num_threads(4);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
 if device.type=='cuda':torch.cuda.manual_seed_all(args.seed);torch.backends.cuda.matmul.allow_tf32=True
 hashes={f'data/{n}.npz':sha(root/f'data/{n}.npz') for n in ['train','static']};expected=json.loads((HERE/'manifest.json').read_text())['datasets'];assert hashes==expected,'Dataset mismatch'
 name=f'temporal11_{args.mode}_s{args.seed}_f{args.fold}';d=root/'train/runs'/name
 if not args.smoke and (d/'DONE').exists():print('SKIP',name);return
 if not args.smoke:d.mkdir(parents=True,exist_ok=True)
 data,fit,val,t,y,ym,stat,grid,stats=prepare(root,args.fold);stat=stat.to(device);grid=grid.to(device);model=Net(args.mode,stat.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0008);epochs=args.epochs;sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008);amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp);loader=DataLoader(torch.utils.data.Subset(data,fit.tolist()),batch_size=args.bs,shuffle=True,num_workers=0,pin_memory=amp);swa=None;n_swa=0;start=time.monotonic()
 print(name,'fit',len(fit),'val',len(val),'params',sum(p.numel() for p in model.parameters()),flush=True)
 for ep in range(epochs):
  model.train();losses=[]
  for step,items in enumerate(loader):
   x,b,raw,c,yt=[i.to(device,non_blocking=amp) for i in items];opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=device.type,enabled=amp):p=model(x,b,raw,stat,c,grid);loss=((p.float()-yt).square().mean((0,2,3))+1e-8).sqrt().mean()
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);scaler.step(opt);scaler.update();losses.append(loss.item())
   if args.smoke and step==1:break
  sched.step();print('epoch',ep+1,'loss',round(float(np.mean(losses)),6),'elapsed',round(time.monotonic()-start,1),flush=True)
  if args.smoke:print('SMOKE OK',name,tuple(p.shape));return
  if ep>=epochs-5:
   state={k:v.detach().cpu().float().clone() for k,v in model.state_dict().items()};n_swa+=1
   if swa is None:swa=state
   else:
    for k in swa:swa[k]+=(state[k]-swa[k])/n_swa
 model.load_state_dict(swa);model.eval();pred=[]
 with torch.no_grad():
  for x,b,raw,c,_ in DataLoader(torch.utils.data.Subset(data,val.tolist()),batch_size=args.bs):
   out=model(x.to(device),b.to(device),raw.to(device),stat,c.to(device),grid).float().cpu().numpy().transpose(0,2,3,1);pred.append(out*NORM+ym)
 p=np.concatenate(pred);p[...,0]=p[...,0].clip(0,100);assert p.shape==(len(val),70,35,4) and np.isfinite(p).all();mask=np.array([int(a[-2:])%3==0 for a in t[val]]);s,rm=metric(p[mask],y[val][mask]);r=dict(name=name,fold=args.fold,mode=args.mode,seed=args.seed,epochs=epochs,bs=args.bs,score=s,rmse=rm,minutes=(time.monotonic()-start)/60,hashes=hashes,source_sha256=sha(Path(__file__)),stats=stats,device=str(device),torch=torch.__version__)
 np.save(d/'val_pred.npy',p.astype('float32'),allow_pickle=False);np.save(d/'val_times.npy',t[val],allow_pickle=False);torch.save(model.state_dict(),d/'model.pt');(d/'result.json').write_text(json.dumps(r,indent=2));(d/'DONE').write_text('OK');print('DONE',json.dumps(r),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=['control','temporal','physics'],required=True);p.add_argument('--fold',type=int,choices=[0,1],required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--epochs',type=int,default=30);p.add_argument('--bs',type=int,default=8);p.add_argument('--device',default='cuda');p.add_argument('--smoke',action='store_true');train(p.parse_args())
