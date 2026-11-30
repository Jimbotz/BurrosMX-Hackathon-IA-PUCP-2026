"""R16 configurations; same model architecture and checkpoint contract as R15."""
import json
import ronda14 as queue
from ronda15 import NEW as R15, META as M15
from ronda8 import BASE
NEW={};META={};VARS=['RH','T','U','V']
FAMILIES=('moe','operator','warp','dilated')

def add(n,opts,family,seed,variant,mask,control):
    assert n not in NEW
    NEW[n]=('exp_r16.py',list(opts),8)
    META[n]=dict(family=family,seed=seed,variant=variant,mask=mask,control=control)

def replace(opts,key,val):
    opts=list(opts);opts[opts.index(key)+1]=val;return opts

def without_vw(opts):
    opts=list(opts)
    if '--vw' in opts:
        i=opts.index('--vw');del opts[i:i+5]
    return opts

def single(opts,i):return without_vw(opts)+['--vw']+['1' if j==i else '0' for j in range(4)]

def teacher_opts(family,seed):
    return list(queue.CFG[f'r14_{family}_addctrl_s{seed}'][1])

for family in FAMILIES:
    for seed in (0,1):
        plain=list(R15[f'r15_{family}_wind_s{seed}'][1]);dist=list(R15[f'r15_{family}_wind_unet_s{seed}'][1]);general=without_vw(dist)
        ctrl=M15[f'r15_{family}_wind_unet_s{seed}']['control']
        if family=='moe':
            ctrl=f'r16_moe_distctrl_s{seed}';add(ctrl,general,family,seed,'control','all',M15[f'r15_{family}_wind_unet_s{seed}']['control'])
        for i,var in enumerate(VARS):
            add(f'r16_{family}_dist_{var.lower()}_s{seed}',single(dist,i),family,seed,'dist_single',var,ctrl)
            if i>=2:add(f'r16_{family}_plain_{var.lower()}_s{seed}',single(plain,i),family,seed,'plain_single',var,f'r15_{family}_wind_s{seed}')
        # OOF targets from teachers of other families. Same alpha/epochs/decoder as existing recipe.
        oo=replace(dist,'--distill_r10',f'train/runs/r16_oof_{family}_f{{fold}}.npy')+['--partial_teacher']
        matched=replace(oo,'--distill_r10','train/runs/r16_matched_f{fold}.npy')
        for target,opts,mask,previous in [('wind',oo,'wind',f'r15_{family}_wind_unet_s{seed}'),('all',without_vw(oo),'all',ctrl)]:
            c=f'r16_{family}_matched_{target}_s{seed}'
            add(c,matched if target=='wind' else without_vw(matched),family,seed,'matched_'+target,mask,previous)
            add(f'r16_{family}_oof_{target}_s{seed}',opts,family,seed,'oof_'+target,mask,c)
for seed in (0,1):
    for epochs in (4,16):
        opts=replace(R15[f'r15_warp_ssl_s{seed}'][1],'--ssl_epochs',str(epochs))
        add(f'r16_warp_ssl{epochs}_s{seed}',opts,'warp',seed,f'ssl{epochs}','all',f'r15_warp_ssl_s{seed}')

MASK={'all':(1,1,1,1),'wind':(0,0,1,1),'thermo':(1,1,0,0),**{v:tuple(int(j==i) for j in range(4)) for i,v in enumerate(VARS)}}

def summary():
    import numpy as np,pandas as pd
    import adaptativo_r14 as a
    tr=np.load(queue.ROOT/'data/train.npz');t=tr['times'].astype(str);Y=tr['Y'];X=tr['X'];q=json.loads((queue.RUNS/'r14_pre_plan.json').read_text())['threshold'];reg=a.regimes(X,q)
    rows=[];pairs=[];cache={}
    def calc(n,f):
        if (n,f) in cache:return cache[n,f]
        _,v,_,_=a.masks(t,f);s=a.hour(t[v])%3==0;l=s&(reg[v]==3);p=a.pred(n,f,t);err=p-Y[v]
        rm=np.sqrt(np.mean(err[s]**2,axis=(0,1,2),dtype=np.float64));rl=np.sqrt(np.mean(err[l]**2,axis=(0,1,2),dtype=np.float64)) if l.any() else np.full(4,np.nan);cache[n,f]=(rm,rl);return rm,rl
    for n,m in META.items():
        for f in (2,1,0):
            if not queue.complete(f'{n}_f{f}',False):continue
            rm,rl=calc(n,f);mask=np.array(MASK[m['mask']],bool);sc=lambda r:float(1-(r[mask]/a.REF[mask]).mean());rows.append(dict(name=n,fold=f,**m,score_mask=sc(rm),like_mask=sc(rl),score=float(1-(rm/a.REF).mean()),**dict(zip(VARS,rm))))
            c=m['control']
            if queue.complete(f'{c}_f{f}',False):
                cr,cl=calc(c,f);pairs.append(dict(name=n,fold=f,**m,delta_mask=sc(rm)-sc(cr),delta_like=sc(rl)-sc(cl)))
    if rows:
        d=pd.DataFrame(rows);d.to_csv(queue.RUNS/'r16_individual.csv',index=False);print(d.groupby(['variant','mask'])[['score_mask','like_mask']].agg(['mean','count']).to_string())
    if pairs:
        d=pd.DataFrame(pairs);d.to_csv(queue.RUNS/'r16_paired.csv',index=False);print(d.groupby(['variant','mask'])[['delta_mask','delta_like']].mean().to_string())
    print('Completos R16',len(rows),'de',len(NEW)*3,flush=True)

if __name__=='__main__':
    queue.CFG.update(R15);queue.CFG.update(NEW);queue.NEW=NEW;queue.summary=summary;queue.main()
