"""DATA07 CV only; same trainer as DATA05, distinct names per execution lane."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from ronda_data05 import config as warp_config, complete, partition
from ronda_data01 import config as base_config
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'train/runs'
VAR=('RH','T','U','V'); MASK={'dual':(0,1,2,3),'thermo':(0,1),'temp':(1,), 'ssl16':(0,1,2,3),'w64':(0,1,2,3),'w96':(0,1,2,3),'w128':(0,1,2,3),'moeall':(0,1,2,3),'moetemp':(1,)}
def tasks(lane):
    confirm=[(s,f) for s in (0,1) for f in (2,1,0) if s==1 or f==0]
    if lane=='pilot': return [(v,s,f) for s,f in confirm for v in ('dual','thermo','temp','ssl16')]
    if lane=='temporal': return [(v,0,f) for f in (2,1) for v in ('moeall','moetemp')]+[(v,s,f) for s in (0,1) for f in (2,1) for v in ('w64','w96','w128')]
    return [(v,s,f) for s,f in confirm for v in ('moeall','moetemp','dual')]
def config(lane,v,s,f):
    if v.startswith('moe'):
        _,c=base_config('moe','dual',s,f,8,4); c[2]=str(ROOT/'train/exp_data05.py'); i=c.index('--vw'); c[i+1:i+5]=['1' if j in MASK[v] else '0' for j in range(4)]
    else:
        _,c=warp_config('warp_dual' if v.startswith('w') else 'warp_'+v,s,f,8,4)
        if v.startswith('w'):c[c.index('--width')+1]=v[1:]
    n=f'data07_{lane}_{v}_s{s}_f{f}';c[c.index('--name')+1]=n; return n,c

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def summary(lane,queue):
    import numpy as np,pandas as pd
    from adaptativo_r14 import regimes,REF
    with np.load(ROOT/'data/train.npz') as tr:t=tr['times'].astype(str);y=tr['Y'];x=tr['X']
    rg=regimes(x,json.loads((RUNS/'r14_pre_plan.json').read_text())['threshold']);rows=[];cache={}
    for (v,s,f),(n,c) in queue:
        if not complete(n):continue
        d=RUNS/n;a=json.loads((d/'args.json').read_text()); assert a['fold']==f and a['seed']==s and not a['full'] and not a['legacy'],n
        m=partition(t,f); tv=np.load(d/'val_times.npy',allow_pickle=False).astype(str);p=np.load(d/'val_pred.npy',allow_pickle=False)
        assert np.array_equal(tv,t[m]) and p.shape==y[m].shape and np.isfinite(p).all() and p[...,0].min()>=0 and p[...,0].max()<=100,n
        sel=np.array([int(h[-2:])%3==0 for h in tv]);like=sel&(rg[m]==3);e=p-y[m]
        def score(k):return 1-np.sqrt(np.mean(e[k]**2,axis=(0,1,2),dtype=np.float64))/REF if k.any() else np.full(4,np.nan)
        r,l=score(sel),score(like);mask=list(MASK[v]);row=dict(name=n,lane=lane,variant=v,seed=s,fold=f,n_eval=int(sel.sum()),n_like=int(like.sum()),score_mask=float(r[mask].mean()),like_mask=float(l[mask].mean()),**{f'score_{z}':float(r[j]) for j,z in enumerate(VAR)},**{f'like_{z}':float(l[j]) for j,z in enumerate(VAR)})
        rows.append(row);cache[v,s,f]=(r,l,row)
    pairs=[]
    for (v,s,f),(r,l,row) in cache.items():
        b={'thermo':'dual','temp':'dual','ssl16':'dual','moetemp':'moeall','w96':'w64','w128':'w64'}.get(v)
        if b and (b,s,f) in cache:
            rr,ll,br=cache[b,s,f];m=list(MASK[v]);pairs.append({**row,'baseline':br['name'],'delta_mask':float((r-rr)[m].mean()),'delta_like':float((l-ll)[m].mean()),**{f'delta_{VAR[j]}':float(r[j]-rr[j]) for j in m}})
    pd.DataFrame(rows).to_csv(RUNS/f'data07_{lane}_individual.csv',index=False)
    if pairs:
        p=pd.DataFrame(pairs);p.to_csv(RUNS/f'data07_{lane}_paired.csv',index=False);print(p.groupby('variant')[['delta_mask','delta_like']].agg(['mean','count']).round(6).to_string())
    print('Completas DATA07:',len(rows),flush=True)
    return len(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--lane',choices=('pilot','temporal','local'),required=True);p.add_argument('--hours',type=float,default=24);p.add_argument('--dry-run',action='store_true');p.add_argument('--summary',action='store_true');a=p.parse_args()
    queue=[(k,config(a.lane,*k)) for k in tasks(a.lane)];print('DATA07 tareas:',len(queue),flush=True)
    if a.dry_run:
        for k,(n,c) in queue:print(n,subprocess.list2cmdline(c))
        return
    if a.summary:return summary(a.lane,queue)
    import torch,psutil
    if not torch.cuda.is_available():raise RuntimeError('CUDA no disponible')
    if not subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip().startswith('ml/'):raise RuntimeError('Usar rama ml/')
    required={'data/train.npz','data/static.npz','train/runs/r14_pre_plan.json','train/exp_data05.py','train/ronda_data05.py','train/ronda_data01.py','train/ronda_data07.py','train/data05_features.py','train/data05_objectives.py'}
    for k,(n,c) in queue:
        if '--distill_r10' in c:required.add(c[c.index('--distill_r10')+1])
    hashes={f:sha(ROOT/f) for f in sorted(required)}
    expected={'data/train.npz':'f5120b7a7cf5661e8e4143a726f2d22d13905d11d878afb60c8ff5cd02444844','data/static.npz':'0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165','train/runs/r14_pre_plan.json':'58dede08036304901a5347a765530b100d664955248d06f22ace558510840e18'}
    expected.update({'train/exp_data05.py': '296b68c646da03b0ebc7e465da0c949d82d410fa0e072d51663d6c13140915b8', 'train/ronda_data05.py': 'ecb7f0c3c85fdc38d7f7dbd51c41bc2bdef1c330eae7b921169ed1e4f8f496bc', 'train/data05_features.py': 'ea1090c26439e6bec3ec5ff96787bca884d53ca3a2eb9977d071d2e8c0cc9316', 'train/data05_objectives.py': '98b609af78a9c99105ca83229bc149db3a2a1330bff9521c4e1366308b27c483'})
    canonical_source_hashes={}
    for f,h in expected.items():
        if f.endswith('.py'):
            canonical=hashlib.sha256((ROOT/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            canonical_source_hashes[f]=canonical
            if canonical!=h:raise RuntimeError(f'Contenido de codigo distinto: {f}; raw={hashes[f]}; LF={canonical}; expected={h}')
            if hashes[f]!=h:print(f'LF equivalent: {f}; raw={hashes[f]}; LF={canonical}',flush=True)
        elif hashes[f]!=h:raise RuntimeError(f'Hash incorrecto: {f}; raw={hashes[f]}; expected={h}')
    deadline=time.monotonic()+a.hours*3600
    for i,(k,(n,c)) in enumerate(queue,1):
        d=RUNS/n;d.mkdir(parents=True,exist_ok=True);plan=d/'data07_provenance.json'; record=dict(command=c[3:],hashes=hashes,canonical_source_hashes=canonical_source_hashes,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),python=sys.version)
        if plan.exists():
            if json.loads(plan.read_text())!=record:raise RuntimeError('Proveniencia distinta: '+n)
        elif any(d.iterdir()):raise RuntimeError('Directorio previo sin manifiesto: '+n)
        else:plan.write_text(json.dumps(record,indent=2))
        if complete(n):print('OMITIDO',n,flush=True);continue
        while psutil.virtual_memory().available<6*2**30:
            if time.monotonic()>=deadline:raise TimeoutError('RAM baja')
            time.sleep(20)
        if time.monotonic()>=deadline:raise TimeoutError('Limite de cola')
        env=dict(os.environ,**{k:'4' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')});print(f'[{i}/{len(queue)}] INICIO {n}',flush=True);t0=time.monotonic()
        with (d/'console.log').open('a',encoding='utf8') as log:
            log.write(repr(c)+'\n');log.flush();r=subprocess.run(c,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,deadline-time.monotonic()))
        if r.returncode or not complete(n):raise RuntimeError(f'{n} ERROR {r.returncode}; revisar console.log')
        print(f'FIN {n} OK {(time.monotonic()-t0)/60:.2f} min',flush=True)
    if summary(a.lane,queue)!=len(queue):raise RuntimeError('Cola incompleta')
if __name__=='__main__':main()
