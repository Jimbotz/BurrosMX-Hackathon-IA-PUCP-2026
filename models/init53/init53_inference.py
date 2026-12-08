"""Correctores congelados de INIT53/INIT52. NO es el ensamble completo.
Entrada: GFS oficial (n,17,13,4) y salida REAL de FUSION41 (n,70,35,4)
para las mismas fechas UTC. No ajusta parámetros, no lee CSV en inferencia.
"""
from pathlib import Path
from datetime import datetime
import hashlib
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.fft import dctn,idctn

HERE=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def load_npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def sat(T):
    c=np.asarray(T,dtype=float)-273.15
    if not np.isfinite(c).all() or np.any((c<=-100)|(c>=100)):raise ValueError('T fuera de rango')
    return np.exp(17.625*c/(c+243.04))

class Corrector:
    # static: ruta al static.npz oficial (se verifica su SHA256); por defecto, folder/static.npz como en el paquete original.
    def __init__(self,folder=HERE,version='init53',static=None):
        if version not in ('init53','init52'):raise ValueError('Versión no reconocida')
        self.version=version;folder=Path(folder)
        import json
        m=json.loads((folder/f'{version}_export_manifest.json').read_text())
        local=folder/f'{version}_local_full.npz';spectral=folder/'frequency47_full_model.npz';static=Path(static) if static else folder/'static.npz'
        # INIT53 referencia el modelo espectral congelado de INIT52.
        m52=json.loads((folder/'init52_export_manifest.json').read_text())
        for path,expected in [(local,m['files'][local.name]),(spectral,m52['files'][spectral.name]),(static,m['input_hashes']['static'])]:
            if sha(path)!=expected:raise ValueError('SHA256 incorrecto: '+str(path))
        self.local=load_npz(local);self.spectral=load_npz(spectral);self.s=load_npz(static)
        s=self.s;yy,xx=np.meshgrid(s['wrf_lats'],s['wrf_lons'],indexing='ij');self.pts=np.stack((yy,xx),-1)
        iy=np.argmin(abs(yy.ravel()[:,None]-s['gfs_lats']),axis=1);ix=np.argmin(abs(xx.ravel()[:,None]-s['gfs_lons']),axis=1)
        self.i=np.clip(iy[:,None]+np.repeat([-1,0,1],3),0,16);self.j=np.clip(ix[:,None]+np.tile([-1,0,1],3),0,12)
        self.weights=np.array([.25,.75,.75,.75] if version=='init53' else [.25,.5,.5,.5])
    def local_predict(self,X):
        x=np.asarray(X,dtype=float).copy();x[...,0]=x[...,0]/100*sat(x[...,1]); F=x[:,self.i,self.j,:].reshape(len(x),2450,36)
        B=RegularGridInterpolator((self.s['gfs_lats'],self.s['gfs_lons']),x.transpose(1,2,0,3),bounds_error=True)(self.pts).transpose(2,0,1,3)
        p=B.reshape(len(F),-1,4).copy();m=self.local
        for a in range(0,2450,64):
            b=min(a+64,2450);E=(F[:,a:b].transpose(1,0,2)-m['mu'][a:b])/m['sd'][a:b];p[:,a:b]+=(E@m['coef'][a:b]+m['mean'][a:b]).transpose(1,0,2)
        p[...,0]=np.clip(100*p[...,0]/sat(p[...,1]),0,100);return p.reshape(B.shape)
    def spectral_predict(self,X,hours):
        m=self.spectral;z=dctn(np.asarray(X,dtype=float),axes=(1,2),norm='ortho')[:,:6,:6,:].reshape(len(X),-1)
        z=(z-m['mu'])/m['sd'];h=hours*2*np.pi/24;H=np.column_stack([np.sin(h),np.cos(h),np.sin(2*h),np.cos(2*h)])
        A=np.column_stack([z,H,*[.5*z*H[:,i,None] for i in range(4)]])
        return (A@m['coef']+m['mean']).reshape(len(X),70,35,2)
    def apply(self,X,t,base):
        X=np.asarray(X);t=np.asarray(t).astype(str);base=np.asarray(base,dtype=float)
        if X.shape!=(len(t),17,13,4) or base.shape!=(len(t),70,35,4) or len(t)==0:raise ValueError('Formas incorrectas')
        if not np.isfinite(X).all() or not np.isfinite(base).all():raise ValueError('Entrada no finita')
        if not all(len(v)==10 and v.isdigit() for v in t) or not np.all(t[1:]>t[:-1]):raise ValueError('Horas no ordenadas o inválidas')
        hours=np.array([datetime.strptime(v,'%Y%m%d%H').hour for v in t]);q=base.copy();zero=hours==0
        if zero.any():q[zero]=(1-self.weights)*base[zero]+self.weights*self.local_predict(X[zero])
        if (~zero).any():
            p=self.spectral_predict(X[~zero],hours[~zero]);d=p-dctn(base[~zero,...,2:],axes=(1,2),norm='ortho');ky=np.pi*np.arange(70)/70;kx=np.pi*np.arange(35)/35
            H=1-np.exp(-.5*2.**2*(ky[:,None]**2+kx[None,:]**2));q[~zero,...,2:]+= .05*idctn(d*H[None,:,:,None],axes=(1,2),norm='ortho')
        if not np.isfinite(q).all() or q[...,0].min()<0 or q[...,0].max()>100:raise ValueError('Salida inválida')
        return q
