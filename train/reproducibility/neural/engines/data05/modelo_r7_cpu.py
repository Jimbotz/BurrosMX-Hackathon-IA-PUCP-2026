"""EOF compression of target residual fields + supervised regression of coefficients."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from threadpoolctl import threadpool_limits
from joblib import parallel_backend
from sklearn.linear_model import Ridge
from sklearn.kernel_approximation import RBFSampler
from modelo import grid,interp,hour,hour_feats
from modelo_r6_cpu import design
REF=np.array([25.360,2.0652,2.6776,2.0876],np.float32)

def features(X,t,cfg):return np.concatenate([design(X,t,cfg['context']),hour_feats(t,True)*2],axis=1)
def fit(X,Y,t,st,mask,cfg):
    x=features(X,t,cfg)[mask]; h=hour(t[mask]); I=interp(X[mask],grid(st)); D=Y[mask]-I
    recent=np.arange(len(h))>=max(0,len(h)-24*cfg['bias_days']); bias=np.stack([D[recent&(h==k)].mean(0) if (recent&(h==k)).any() else D[h==k].mean(0) for k in range(24)]).astype(np.float32)
    y=((D-bias[h])/REF).reshape(len(h),-1); sc=StandardScaler().fit(x); xx=sc.transform(x).astype(np.float32); p=PCA(n_components=min(cfg['components'],len(x)-1,x.shape[1]),svd_solver='randomized',random_state=17); z=p.fit_transform(xx); z=z/np.maximum(p.explained_variance_**.5,1e-5); eof=PCA(n_components=min(cfg['rank'],len(x)-1,y.shape[1]),svd_solver='randomized',random_state=23); q=eof.fit_transform(y)
    if cfg['kind']=='pls': reg=PLSRegression(n_components=min(16,z.shape[1],len(z)-1),scale=False,max_iter=300); reg.fit(z,q); rff=None
    elif cfg['kind']=='trees': reg=ExtraTreesRegressor(n_estimators=cfg['trees'],min_samples_leaf=cfg['leaf'],max_features=.75,n_jobs=cfg['threads'],random_state=17); reg.fit(z,q); rff=None
    elif cfg['kind']=='hist':
        reg=MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=cfg['trees'],max_leaf_nodes=15,min_samples_leaf=cfg['leaf'],l2_regularization=2.,early_stopping=False,random_state=17),n_jobs=cfg['threads']); rff=None
        with threadpool_limits(limits=1),parallel_backend('threading'):reg.fit(z,q)
    else:
        rff=RBFSampler(gamma=1/z.shape[1],n_components=cfg['rff'],random_state=17); zz=rff.fit_transform(z); reg=Ridge(alpha=cfg['alpha']); reg.fit(zz,q)
    return dict(sc=sc,p=p,eof=eof,reg=reg,rff=rff,bias=bias)
def predict(X,t,st,s,cfg):
    z=s['p'].transform(s['sc'].transform(features(X,t,cfg)))/np.maximum(s['p'].explained_variance_**.5,1e-5); z=s['rff'].transform(z) if s['rff'] is not None else z; 
    if cfg['kind']=='hist':
        with threadpool_limits(limits=1),parallel_backend('threading'):q=s['reg'].predict(z)
    else:q=s['reg'].predict(z)
    out=interp(X,grid(st))+s['bias'][hour(t)]; out+=cfg['strength']*s['eof'].inverse_transform(q).reshape(out.shape).astype(np.float32)*REF; out[...,0]=out[...,0].clip(0,100); assert np.isfinite(out).all(); return out
