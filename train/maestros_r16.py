"""Forward cross-fit teachers, using only train. No test.npz access."""
import argparse,json,sys,os,time,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from ronda16 import teacher_opts,queue,FAMILIES
from ronda15 import NEW as R15
from io_retry_r16 import replace_retry
FOLDS={0:('2024061600','2024070100'),1:('2024060100','2024061600'),2:('2024051600','2024060100'),3:('2024031600','2024040100'),4:('2024040100','2024041600'),5:('2024041600','2024050100'),6:('2024050100','2024051600')}
TEACHERS=('moe','warp','operator')

def partition(t,f):
    lo,hi=FOLDS[f];end=(pd.to_datetime(lo,format='%Y%m%d%H')-pd.Timedelta(hours=24)).strftime('%Y%m%d%H');return t<end,(t>=lo)&(t<hi)

def read_teacher(root,t,f,family):
    name=f'r16_teacher_{family}_f{f}' if f>=3 else f'r14_{family}_addctrl_s0_f{f}'
    p=root/name;c=json.loads((p/'args.json').read_text());assert (p/'DONE').is_file() and c['fold']==f and not c.get('full') and not c.get('legacy') and not c.get('distill_r10'),name
    assert c.get('arch_r6')==family and c.get('seed')==0,name
    _,v=partition(t,f);assert np.array_equal(np.load(p/'val_times.npy').astype(str),t[v]),name
    z=np.load(p/'val_pred.npy',mmap_mode='r');assert z.shape==(v.sum(),70,35,4) and np.isfinite(z).all(),name
    return name,v,z

def assemble(t,shape,fold,sources):
    fit=np.ones(len(t),bool) if fold=='full' else partition(t,int(fold))[0];out=np.full(shape,np.nan,np.float32);seen=np.zeros(len(t),bool)
    for v,pp in sources:
        ix=np.flatnonzero(v);use=fit[ix];idx=ix[use]
        assert not seen[idx].any();out[idx]=np.mean([p[use] for p in pp],axis=0,dtype=np.float32);seen[idx]=True
    assert not np.isfinite(out[~fit]).any();assert seen.sum()>=.2*fit.sum()
    return out,int(seen.sum()),int(fit.sum())

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu-threads',type=int,default=4);p.add_argument('--max-batch',type=int,default=8);p.add_argument('--hours',type=float,default=48);p.add_argument('--dry-run',action='store_true');p.add_argument('--build-only',action='store_true');args=p.parse_args();R=queue.RUNS;ROOT=queue.ROOT;end=time.monotonic()+args.hours*3600
    for f in (3,4,5,6):
        for family in TEACHERS:
            name=f'r16_teacher_{family}_f{f}';cmd=[sys.executable,'-u',str(ROOT/'train/exp_r16.py'),'--name',name,'--threads',str(args.gpu_threads),*teacher_opts(family,0),'--fold',str(f),'--device','cuda','--bs',str(min(8,args.max_batch)),'--predict_bs',str(min(8,args.max_batch))]
            if args.dry_run:print('INICIO',name,' '.join(cmd[2:]));continue
            if args.build_only or queue.complete(name,False):continue
            if time.monotonic()>=end:raise SystemExit('Presupuesto maestros agotado; reanudar mismo comando')
            d=R/name;d.mkdir(parents=True,exist_ok=True);print('INICIO',name,flush=True)
            with (d/'console.log').open('a',encoding='utf8') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            assert queue.complete(name,False);print('FIN',name,'OK',flush=True)
    if args.dry_run:return
    with np.load(ROOT/'data/train.npz') as tr:t=tr['times'].astype(str);shape=tr['Y'].shape
    manifest=[]
    for student in FAMILIES:
        families=[f for f in TEACHERS if f!=student];sources={}
        for f in (3,4,5,6,2,1,0):
            packs=[read_teacher(R,t,f,k) for k in families];sources[f]=(packs[0][1],[x[2] for x in packs],[x[0] for x in packs]);assert all(np.array_equal(x[1],packs[0][1]) for x in packs)
        for fold in (2,1,0,'full'):
            fs={2:(3,4,5,6),1:(3,4,5,6,2),0:(3,4,5,6,2,1),'full':(3,4,5,6,2,1,0)}[fold]
            out,n,fit=assemble(t,shape,fold,[(sources[f][0],sources[f][1]) for f in fs]);target=R/f'r16_oof_{student}_f{fold}.npy';temp=target.with_suffix('.tmp.npy');np.save(temp,out);replace_retry(temp,target);del out
            info=dict(student=student,fold=fold,rows=n,fit_rows=fit,teachers=[k for f in fs for k in sources[f][2]],path=target.name);manifest.append(info);print(info,flush=True)
            mask=np.isfinite(np.load(target,mmap_mode='r')[:,0,0,0]);mt=R/f'r16_matched_f{fold}.npy'
            if student==FAMILIES[0]:
                original=np.load(R/f'maestro_f{fold}.npy',mmap_mode='r');assert original.shape==shape and np.isfinite(original[mask]).all()
                masked=np.full(shape,np.nan,np.float32);masked[mask]=original[mask];tmp=mt.with_suffix('.tmp.npy');np.save(tmp,masked);replace_retry(tmp,mt);del masked
                manifest.append(dict(student='matched_original',fold=fold,rows=n,fit_rows=fit,teachers=[f'maestro_f{fold}.npy'],path=mt.name))
            else:assert np.array_equal(mask,np.isfinite(np.load(mt,mmap_mode='r')[:,0,0,0]))
    (R/'r16_teacher_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
