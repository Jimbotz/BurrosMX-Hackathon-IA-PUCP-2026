import argparse,json,sys,os
from pathlib import Path
import numpy as np,torch,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cpu_noche import masks,score,REF
from modelo import interp,grid,hour,static_feats
from modelo_r14_daily import Daily14,pack,prepare,infer

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--fold',type=int,default=0);p.add_argument('--full',action='store_true');p.add_argument('--threads',type=int,default=4);p.add_argument('--device',default='cuda');p.add_argument('--width',type=int,default=24);p.add_argument('--kind',choices=['gru','conv'],default='gru');p.add_argument('--epochs',type=int,default=26);p.add_argument('--seed',type=int,default=0);p.add_argument('--teacher',default='');p.add_argument('--bs',type=int,default=1);a=p.parse_args();c=vars(a)
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);np.random.seed(a.seed);dev=a.device
    tr=np.load(ROOT/'data/train.npz');X,Y,t=tr['X'],tr['Y'],tr['times'].astype(str);st=dict(np.load(ROOT/'data/static.npz'));m,v,ts,end=masks(t,a.fold,a.full);h=hour(t);I=interp(X,grid(st));D=Y-I;recent=m & np.asarray(ts>=end-pd.Timedelta(days=14));bias=np.stack([D[recent&(h==j)].mean(0) if (recent&(h==j)).any() else D[m&(h==j)].mean(0) for j in range(24)]).astype(np.float32);B=I+bias[h]
    s=dict(bias=bias,mu_x=X[m].mean((0,1,2)),sd_x=np.maximum(X[m].std((0,1,2)),1e-6),mu_y=Y[m].mean((0,1,2)),sd_y=np.maximum(Y[m].std((0,1,2)),1e-6),scale=np.maximum((Y[m]-B[m]).std((0,1,2)),1e-6),static=static_feats(st['dem'],True))
    target=Y.copy()
    if a.teacher:
        A=np.load(ROOT/a.teacher);assert A.shape==Y.shape and np.isfinite(A[m]).all()
        if not a.full:assert not np.isfinite(A[~m]).any()
        target[m]=.3*Y[m]+.7*A[m];del A
    x,mask,b,_,di,hh=prepare(X,t,st,s);r,_,_,_=pack((target-B)/s['scale'],t);keep=np.zeros(mask.shape,bool);keep[di[m],hh[m]]=True;ids=np.flatnonzero(keep.any(1));assert not (mask[ids]&~keep[ids]).any(), 'Dia parcialmente fuera de train';out=ROOT/'train/runs'/a.name;out.mkdir(parents=True,exist_ok=True)
    net=Daily14(st,s['static'],a.width,a.kind).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.0015);steps=int(np.ceil(len(ids)/a.bs));sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0015,epochs=a.epochs,steps_per_epoch=steps);swa=torch.optim.swa_utils.AveragedModel(net);amp=dev=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp);sc=torch.tensor(s['scale'],device=dev);ref=torch.tensor(REF,device=dev);ck=out/'resume.ckpt';start=0
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=False);assert z['args']==c;net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);sched.load_state_dict(z['sched']);swa.load_state_dict(z['swa']);scaler.load_state_dict(z['scaler']);np.random.set_state(z['np']);torch.set_rng_state(z['torch']);ids=z['ids'];start=z['epoch'];
        if amp:torch.cuda.set_rng_state_all(z['cuda'])
    for ep in range(start,a.epochs):
        net.train();np.random.shuffle(ids)
        for j in range(0,len(ids),a.bs):
            ii=ids[j:j+a.bs];xt,mt,bt,rt=[torch.from_numpy(q[ii]).to(dev) for q in (x,mask,b,r)];kt=torch.from_numpy(keep[ii]).to(dev);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=amp): pred=net(xt,mt,bt)
            e=(pred.float()-rt)*sc;loss=((e[kt].square().mean((0,1,2))+1e-8).sqrt()/ref).mean();assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.step(opt);scaler.update();sched.step()
        if ep+1>=a.epochs//2+1:swa.update_parameters(net)
        torch.save(dict(args=c,epoch=ep+1,net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),swa=swa.state_dict(),scaler=scaler.state_dict(),np=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if amp else None,ids=ids),out/'resume.tmp');os.replace(out/'resume.tmp',ck);print('ep',ep+1,'loss',float(loss),flush=True)
    net=swa.module;torch.save(net.state_dict(),out/'model.pt');np.savez(out/'stats.npz',**s);(out/'args.json').write_text(json.dumps(c,indent=2));result=dict(name=a.name,args=c,protocol='forward')
    if a.full:
        te=np.load(ROOT/'data/test.npz');P=infer(net,te['X'],te['times'].astype(str),st,s,dev);assert np.isfinite(P).all();np.save(out/'test_pred.npy',P)
    else:
        P=infer(net,X,t,st,s,dev)[v];assert np.isfinite(P).all();np.save(out/'val_pred.npy',P);np.save(out/'val_times.npy',t[v]);result.update(score(P,Y[v],t[v]))
    (out/'result.json').write_text(json.dumps(result,indent=2));(out/'DONE').write_text('ok');ck.unlink(missing_ok=True);print(result,flush=True)
if __name__=='__main__':main()
