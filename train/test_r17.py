import numpy as np,torch
from r17_objectives import weights_from_train,speed_loss
from ronda17 import META,NEW
from adaptativo_r17 import mixes
from ronda16 import MASK
from ronda15 import NEW as R15

def main():
    assert len(NEW)==32==len(META)
    for n,m in META.items():
        assert m['control'] in R15 and m['mask']=='wind'
        opts=NEW[n][1];base=R15[m['control']][1];assert opts[:len(base)]==base
        i=opts.index('--vw');assert opts[i+1:i+5]==['0','0','1','1']
    rng=np.random.default_rng(12); X=rng.normal(size=(32,17,13,4)).astype('float32');t=np.datetime64('2024-04-01T00')+np.arange(32)*np.timedelta64(24,'h');fit=np.arange(32)<24
    for mode in ('none','recent','group'):
        w,meta=weights_from_train(X,t,fit,mode)
        assert np.isfinite(w).all() and (w>0).all() and np.isclose(w[fit].mean(),1)
        alt=X.copy();alt[~fit]*=1000;w2,meta2=weights_from_train(alt,t,fit,mode);np.testing.assert_array_equal(w,w2);assert meta==meta2
    w,_=weights_from_train(X,t,fit,'recent');assert w[0]<w[23]
    pred=torch.randn(3,5,4,4,requires_grad=True);y=torch.randn_like(pred);base=torch.randn_like(pred);scale=torch.tensor([10.,1.,2.,3.]);weight=torch.ones(3,1,1,1)
    loss=speed_loss(pred,y,base,scale,weight);loss.backward();assert torch.isfinite(loss) and torch.isfinite(pred.grad).all() and torch.count_nonzero(pred.grad[...,:2])==0
    zero=torch.zeros_like(pred,requires_grad=True);loss=speed_loss(zero,zero,zero,scale,weight);loss.backward();assert torch.isfinite(zero.grad).all()
    assert speed_loss(y,y,base,scale,weight)<1e-3
    w=np.zeros((4,8,3,4,5));w[...,0]=1;old=mixes(w,[([1,2],.2,'all'),([3],.35,'U')]);new=mixes(old,[([4],.1,'V')]);assert np.allclose(new.sum(-1),1) and np.array_equal(old[...,:3,:],new[...,:3,:]) and np.allclose(new[...,3,4],.1)
    print('R17 OK: 32 configs, exact control args, train-only weights, speed gradients, masked blends.')
if __name__=='__main__':main()
