"""Synthetic checks for R15 losses, mask, blend, Gram math and queue integrity."""
import sys
from pathlib import Path
import numpy as np,torch
from scipy.fft import dctn
from torch import nn
from r15_objectives import masked_loss,pretrain,distill_target,wind_band_mask,wind_band_operator,wind_band_rmse
from adaptativo_r15 import blend,diversity,metric,sse,weights,plus
from ronda15 import NEW,META
from modelo_r14 import build
from modelo import static_feats

def check_wind_band():
    latitudes = np.linspace(-10.26, -8.4, 70)
    longitudes = np.linspace(-78.03, -77.1, 35)
    error = torch.randn(3, 70, 35, 2, requires_grad=True)
    weight = torch.tensor([.5, 1., 1.5]).reshape(3, 1, 1, 1)
    operator = wind_band_operator(latitudes, longitudes, 'cpu')
    actual = wind_band_rmse(error, weight, operator)
    mask = wind_band_mask(latitudes, longitudes)
    transformed = dctn(error.detach().numpy(), axes=(1, 2), norm='ortho')
    expected = np.sqrt((transformed[:, mask].astype(np.float64)**2 * weight.numpy()[:, 0]).sum((0, 1))
                       / (3 * 70 * 35) + 1e-8).mean()
    np.testing.assert_allclose(actual.item(), expected, rtol=1e-6)
    actual.backward()
    assert torch.isfinite(error.grad).all() and torch.count_nonzero(error.grad) > 0
    assert wind_band_rmse(torch.ones_like(error), weight, operator).item() < .00011
    error.grad = None
    u_only = wind_band_rmse(error[..., :1], weight, operator)
    np.testing.assert_allclose(u_only.item(), np.sqrt((transformed[:, mask, 0]**2 * weight.numpy()[:, 0, 0]).sum()
                                                    / (3 * 70 * 35) + 1e-8), rtol=1e-6)
    u_only.backward()
    assert torch.count_nonzero(error.grad[..., 0]) > 0 and torch.count_nonzero(error.grad[..., 1]) == 0


def main():
    torch.set_num_threads(2);rng=np.random.default_rng(15);torch.manual_seed(15)
    check_wind_band()
    y=rng.normal(size=(3,70,35,4)).astype('f');t=y+rng.normal(size=y.shape).astype('f');alpha=.3
    lo=distill_target(y,t,alpha,'low');hi=distill_target(y,t,alpha,'high');all_=distill_target(y,t,alpha,'all');assert np.allclose(lo+hi-y,all_,atol=1e-6)
    assert np.allclose(distill_target(y,t,1,'high'),y)
    st=dict(gfs_lats=np.linspace(-7.25,-11.25,17),gfs_lons=np.linspace(-79,-76,13),wrf_lats=np.linspace(-10.26,-8.4,70),wrf_lons=np.linspace(-78.03,-77.1,35),dem=np.linspace(100,5500,2450,dtype='f').reshape(70,35));S=static_feats(st['dem'],True)
    cfg=dict(feats=['vap','daily','wind'],lags=[-3,-2,-1,0,1,2,3],init=True,hour_onehot=True,width=8,rank_r6=8,arch_r6='moe')
    m=build(cfg,st,S);x=torch.randn(3,m.L*m.C,17,13);before=m.enc[0].weight.detach().clone();pretrain(m,x,1,2,.001);assert not torch.equal(before,m.enc[0].weight)
    p=m(x,torch.randn(3,26),torch.randn(3,4,70,35));p.retain_grad();(p[...,2:].square().mean()).backward();assert torch.count_nonzero(p.grad[...,:2])==0 and torch.count_nonzero(p.grad[...,2:])>0
    K=5;err=rng.normal(size=(4,8,3,4,K,7));G=err@err.swapaxes(-1,-2);N=np.full((4,8,3),7);M=err.sum(-1);data=(G,M,N);w=weights(data,[0,1,2],K);wm=blend(w,[3,4],.1,'wind');assert np.allclose(wm.sum(-1),1) and np.array_equal(wm[...,:2,:],w[...,:2,:]);assert np.all(wm[...,2:,3:]>0)
    assert len(diversity(data,w,[3,4],'wind',2))==2
    ss=sse(G,wm,wm);direct=np.einsum('ghzvi,ghzvip->ghzvp',wm,err);assert np.allclose(ss,(direct**2).sum(-1));assert np.isfinite(metric(ss,N)[0]);assert np.allclose(plus(data,data)[0],2*G)
    assert len(NEW)==48 and set(NEW)==set(META);assert all(META[n]['mask']=='wind' for n in NEW if '--vw' in NEW[n][1]);print('R15 OK: SSL, bandas, especialistas, mezcla, diversidad y 48 configuraciones.')
if __name__=='__main__':main()
