"""Synthetic regression tests; do not open official data."""
import numpy as np
import pandas as pd
import torch
from ronda16 import NEW,META,MASK,VARS
from maestros_r16 import assemble,partition
import adaptativo_r16 as r
import adaptativo_r15 as m

def main():
    assert len(NEW)==86 and set(NEW)==set(META)
    for n,(_,opts,_) in NEW.items():
        mask=META[n]['mask'];actual=tuple(map(float,opts[opts.index('--vw')+1:opts.index('--vw')+5])) if '--vw' in opts else (1,1,1,1)
        assert actual==MASK[mask],n
        if '_oof_' in n or '_matched_' in n:assert '--partial_teacher' in opts
        assert all(np.all(np.array(MASK[k])<=np.array(MASK[mask])) for k in r.masks_for(mask))
    rng=np.random.default_rng(16);t=pd.date_range('2024-02-18','2024-06-30 23:00',freq='h').strftime('%Y%m%d%H').to_numpy().astype(str);shape=(len(t),2,2,4);src=[]
    for f in (3,4,5,6,2,1,0):
        fit,v=partition(t,f);assert max(t[fit])<min(t[v]);p=np.full((v.sum(),2,2,4),float(f),np.float32);src.append((v,[p,p+2]))
    for fold in (2,1,0,'full'):
        out,n,fit=assemble(t,shape,fold,src);mask=np.isfinite(out[:,0,0,0]);expected=np.ones(len(t),bool) if fold=='full' else partition(t,fold)[0];assert not (mask&~expected).any() and n==mask.sum() and fit==expected.sum();assert np.isnan(out[t<'2024031600']).all()
    K=6;err=rng.normal(size=(4,8,3,4,K,5));G=err@err.swapaxes(-1,-2);N=np.full((4,8,3),5);data=(G,err.sum(-1),N);w=r.recipe_weights(data,[0,1,2],[3,4],K);ww=r.blend(w,[5],.2,'V');assert np.allclose(ww.sum(-1),1) and np.array_equal(ww[...,:3,:],w[...,:3,:]);assert np.allclose(ww[...,3,5],.2)
    s=m.sse(G,w,w);sc=m.metric(s,N)[0];sl=m.metric(s,N,True)[0];products=r.group_products(data,data,w,w,[5]);row=r.evaluate_pair(data,data,(sc,sc,sl,s,s),products,'V',.2);assert abs(row['f1']-r.exact(data,ww)[0])<1e-10
    joint=r.mixes(w,[([5],.2,'U'),([5],.35,'V')]);assert np.array_equal(joint[...,:2,:],w[...,:2,:]) and np.allclose(joint.sum(-1),1)
    x=torch.randn(2,3,4,4,requires_grad=True);(x[...,3].square().mean()).backward();assert torch.count_nonzero(x.grad[...,:3])==0
    print('R16 OK: 86 configs, masks, temporal OOF coverage, Gram score and joint blends.')
if __name__=='__main__':main()
