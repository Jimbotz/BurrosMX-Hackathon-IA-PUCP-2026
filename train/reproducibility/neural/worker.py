"""Inference workers. Separate interpreter per historical source snapshot.
Read only weights/configs/statistics and supplied hourly GFS, never archived predictions.
"""
from pathlib import Path
import argparse, gc, json, sys, hashlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
H=Path(__file__).resolve().parent

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def require(c,m):
    if not c:raise RuntimeError(m)
def setup(group):
    root=H/'engines'/group
    for rel,h in js(root/'source_manifest.json').items():require(sha(root/rel)==h,'source hash '+rel)
    sys.path[:0]=[str(root),str(root/'train')]
    return root

def data05_predict(d,X,t,st,ids,device):
    from modelo import coarse_feats,grid,interp,hour_feats
    from modelo_r8 import oro_feats
    from modelo_r9 import sx_feats
    from modelo_r14 import wind_extra
    from data05_features import build,apply_base,context
    c=js(d/'args.json');s=load(d/'stats.npz');require(c.get('full') is True,'not FULL '+str(d))
    W=context(coarse_feats(X,t,c['feats']),t,c,s)
    base=apply_base(X,interp(X,grid(st)),t,s);hi=(base-s['mu_y'])/s['sd_y']
    if c.get('oro_r8'):hi=np.concatenate([hi,(oro_feats(X,st)-s['mu_o'])/s['sd_o']],-1)
    if c.get('sx_r9'):hi=np.concatenate([hi,(sx_feats(X,st)-s['mu_s'])/s['sd_s']],-1)
    if c.get('wind_r14','none')!='none':hi=np.concatenate([hi,wind_extra(X,st,s['scale'])],-1)
    hh=hour_feats(t,c.get('hour_onehot'));net=build(c,st,s['static']).to(device)
    net.load_state_dict(torch.load(d/'model.pt',map_location='cpu',weights_only=True),strict=True);net.eval()
    def tensor(a):return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32,device=device)
    sc=tensor(s['scale']);bs=int(c.get('predict_bs',8));out=np.empty((len(ids),70,35,4),np.float32)
    # Run on original hourly batch boundaries; requested hours are selected afterwards.
    with torch.no_grad():
        for k in np.unique(ids//bs):
            i=int(k)*bs;sl=slice(i,min(i+bs,len(t)));lo=tensor(W[sl]).permute(0,1,4,2,3).flatten(1,2);h=tensor(hi[sl]).permute(0,3,1,2)
            p=(tensor(base[sl])+net(lo,tensor(hh[sl]),h).float()*sc).cpu().numpy();j=np.flatnonzero(ids//bs==k);out[j]=p[ids[j]-i]
    out[...,0]=out[...,0].clip(0,100);return out

def geometry(st):
    lat,lon=np.meshgrid(st['wrf_lats'],st['wrf_lons'],indexing='ij');gx=2*(lon-st['gfs_lons'][0])/(st['gfs_lons'][-1]-st['gfs_lons'][0])-1;gy=2*(lat-st['gfs_lats'][0])/(st['gfs_lats'][-1]-st['gfs_lats'][0])-1
    grid=torch.tensor(np.stack([gx,gy],-1)[None],dtype=torch.float32)
    dem=st['dem'].astype(np.float32);dy,dx=np.gradient(dem)
    stat=np.stack([(dem-3000)/1500,dx/350,dy/350,(dem-gaussian_filter(dem,1))/300,(dem-gaussian_filter(dem,3))/600,(dem-gaussian_filter(dem,6))/1000,gx,gy],0).astype(np.float32)
    return grid,torch.tensor(stat[None])
def raw_interp(X,grid):
    return F.grid_sample(torch.from_numpy(X.transpose(0,3,1,2).copy()),grid.expand(len(X),-1,-1,-1),align_corners=True,padding_mode='border').numpy().transpose(0,2,3,1).copy()
def frozen_temporal_stats(train,st):
    # Same training-only computation as original train_next.py, including float32 reductions.
    tr=load(train);X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str);grid,_=geometry(st);res=Y-raw_interp(X,grid);h=np.array([int(v[-2:]) for v in t]);g=res.mean(0);bias=np.stack([(res[h==k].sum(0)+8*g)/(np.sum(h==k)+8) for k in range(24)])
    return dict(xm=X.mean((0,1,2)),xs=X.std((0,1,2)).clip(1e-5),ym=Y.mean((0,1,2)),bias=bias)
def temporal_inputs(X,t,st,s,rad):
    from train11 import NORM,pdtime
    grid,stat=geometry(st);raw=raw_interp(X,grid);h=np.array([int(v[-2:]) for v in t]);base=raw+s['bias'][h];xn=(X-s['xm'])/s['xs'];dt=pdtime(t);lookup={int(k):i for i,k in enumerate(dt)};seq=np.zeros((len(t),2*rad+1,5,17,13),np.float32)
    for i in range(len(t)):
        for j,lag in enumerate(range(-rad,rad+1)):
            b=lookup.get(int(dt[i])+lag,-1);seq[i,j,:4]=(xn[b] if b>=0 else xn[i]).transpose(2,0,1);seq[i,j,4]=float(b>=0)
    clock=np.stack([f(h*2*np.pi*k/24) for k in range(1,5) for f in [np.sin,np.cos]],1).astype(np.float32)
    ch=lambda a:torch.tensor(a.transpose(0,3,1,2).copy(),dtype=torch.float32)
    return (torch.from_numpy(seq),ch((base-s['ym'])/NORM),ch(raw),torch.from_numpy(clock)),grid,stat

def temporal_predict(name,d,X,t,st,ids,device,s):
    from train11 import Net,NORM
    from train_next import AttNet
    mode={'fusion11_control_s0_full':'control','fusion11_temporal_s0_full':'temporal','fusion12_att6_s0_full':'att6'}[name];rad=6 if mode=='att6' else 3
    result=js(d/'result.json') if (d/'result.json').exists() else js(next((H/'metadata'/name).rglob('result.json')))
    for k,key in [('xm','x_mean'),('xs','x_std'),('ym','y_mean')]:require(np.array_equal(s[k],np.asarray(result['stats'][key],np.float32)),name+' training stats mismatch '+key)
    inputs,grid,stat=temporal_inputs(X,t,st,s,rad);net=(AttNet(rad,False) if mode=='att6' else Net(mode,8)).to(device);net.load_state_dict(torch.load(d/'model.pt',map_location='cpu',weights_only=True),strict=True);net.eval();grid=grid.to(device);stat=stat.to(device);out=np.empty((len(ids),70,35,4),np.float32)
    # Original train_next inference batches begin at start of test segment.
    bs=8
    with torch.no_grad():
        for k in np.unique(ids//bs):
            i=int(k)*bs;sl=slice(i,min(i+bs,len(t)));x,b,r,c=[v[sl].to(device) for v in inputs];q=net(x,b,r,stat,c,grid).float().cpu().numpy().transpose(0,2,3,1)*NORM+s['ym'];j=np.flatnonzero(ids//bs==k);out[j]=q[ids[j]-i]
    out[...,0]=out[...,0].clip(0,100);return out

def local_predict(d,X,t,st,ids,device):
    import train38 as tr
    from close94 import load_seed
    ck=load_seed(d/'model.pt');require(ck['family']=='local_seed' and ck['fold']=='full','local identity');grid,static=tr.geography(st);net=tr.Net(ck['config'],grid,static);net.load_state_dict(ck['state'],strict=True);net.to(device);ctx,bn,base=tr.make_inputs(X,t,ck['mu'],ck['sd'],ck['bias'],grid);return tr.infer(net,ctx,bn,base,device)[ids]

def run(a):
    torch.set_num_threads(4);device=a.device
    if device=='cuda':require(torch.cuda.is_available(),'CUDA not available');torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    z=load(a.input);X,t,ids=z['X'],z['times'].astype(str),z['indices'];st=load(a.static);runs=js(a.runs);a.out.mkdir(parents=True,exist_ok=True)
    if a.group=='r17':
        root=setup('r17');from replay68 import predict_member
        from replay64_r17_recipe import combine,regimes,hour
        plan=js(root/'r17_meta_plan.json');m=plan['candidates']['selected'];P=[];configs=js(root/'configs.json')
        for i,name in enumerate(m['members']):
            d=Path(runs[name]);require(js(d/'args.json')==configs[name],'R17 args mismatch '+name);p=predict_member(d,X,t,st,ids,device,configs[name]);P.append(p);print('R17',i+1,len(m['members']),name,flush=True)
            if device=='cuda':torch.cuda.empty_cache()
        pred=combine(P,t[ids],regimes(X,float(plan['threshold']))[ids],np.digitize(st['dem'],[1000,3000]),np.asarray(m['weights'],float),np.asarray(m['bias'],float));np.save(a.out/'R17.npy',pred,allow_pickle=False)
        return
    if a.group=='r30':
        root=setup('r30');from replay67_r30 import replay
        for name,d in runs.items():
            d=Path(d);p=replay(root,root,X,t,st,js(d/'args.json'),load(d/'stats.npz'),d/'model.pt',device)[ids]
            require(p.shape==(len(ids),70,35,4) and np.isfinite(p).all(),'R30 shape');np.save(a.out/(name+'.npy'),p,allow_pickle=False);print('R30',name,'OK',flush=True)
        return
    if a.group=='data05':setup('data05');fn=lambda n,d:data05_predict(d,X,t,st,ids,device)
    elif a.group=='temporal':
        sys.path.insert(0,str(H/'original_sources/fusion12_trainer'));s=load(a.temporal_stats);fn=lambda n,d:temporal_predict(n,d,X,t,st,ids,device,s)
    elif a.group=='local':fn=lambda n,d:local_predict(d,X,t,st,ids,device)
    else:raise ValueError(a.group)
    for name,d in runs.items():
        p=fn(name,Path(d));require(p.shape==(len(ids),70,35,4) and np.isfinite(p).all(),'invalid output '+name);np.save(a.out/(name+'.npy'),p,allow_pickle=False);print(a.group,name,'OK',flush=True);del p;gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=['r17','r30','data05','temporal','local'],required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--static',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--temporal-stats',type=Path);p.add_argument('--device',default='cuda');run(p.parse_args())
