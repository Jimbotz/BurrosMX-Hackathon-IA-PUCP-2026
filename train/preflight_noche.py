import importlib.util,shutil,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from modelo_noche import build
print('Python:',sys.version,'PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available())
if torch.cuda.is_available(): print('GPU:',torch.cuda.get_device_name(0),'VRAM GiB:',torch.cuda.get_device_properties(0).total_memory/1024**3)
for m in ['lightgbm','sklearn','scipy','psutil']:print(m, bool(importlib.util.find_spec(m)))
print('Disco libre GiB:',round(shutil.disk_usage(ROOT).free/1024**3,1))
try:
 import psutil
 print('RAM disponible GiB:',round(psutil.virtual_memory().available/1024**3,1))
except ImportError:pass
st={ 'dem':np.random.default_rng(0).normal(size=(70,35)).astype(np.float32),'gfs_lats':np.linspace(-7.25,-11.25,17),'gfs_lons':np.linspace(-79,-76,13),'wrf_lats':np.linspace(-10.26,-8.4,70),'wrf_lons':np.linspace(-78.03,-77.1,35)}
from modelo import static_feats
S=static_feats(st['dem']); torch.set_num_threads(2)
for extra in [{},{'xattn':True,'postnorm':True},{'convlstm':True},{'swin':True}]:
 cfg={'feats':[],'lags':[-1,0,1],'width':16,**extra}; net=build(cfg,st,S); y=net(torch.randn(1,12,17,13),torch.randn(1,2),torch.randn(1,4,70,35)); assert y.shape==(1,70,35,4) and torch.isfinite(y).all(); y.square().mean().backward(); print('Smoke forward/backward OK',extra)
for f in ['train.npz','test.npz','static.npz','sample_submission.csv']:print(f,(ROOT/'data'/f).exists())
