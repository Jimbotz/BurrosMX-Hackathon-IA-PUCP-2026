"""
Maestro para destilación (R10): promedio simple de un pool FIJO de modelos (R6–R9, familia ResearchNet), cada uno
del mismo fold, prediciendo todas las horas del train. Sin fuga: los modelos del fold f solo vieron datos anteriores
al fold f; las horas fuera del train del fold quedan en NaN y el alumno no las usa. El pool se fija antes de mirar F0.

  python train/maestro.py --fold 0 --names r8_moe_ctrl r8_warp_oro ...     -> train/runs/maestro_f0.npy
  python train/maestro.py --full --names ...                                -> train/runs/maestro_ffull.npy
  python train/maestro.py --out maestro2 --fold 0 --names ...               -> train/runs/maestro2_f0.npy (2.ª generación)
"""
import argparse, sys
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modelo_r12 import Corrida12  # noqa: E402  (R6–R12)

p = argparse.ArgumentParser(); p.add_argument('--fold', type=int); p.add_argument('--full', action='store_true'); p.add_argument('--names', nargs='+', required=True); p.add_argument('--out', default='maestro')
a = p.parse_args(); assert a.full or a.fold is not None
FOLDS = {0: '2024061600', 1: '2024060100', 2: '2024051600'}
tr = np.load(ROOT / 'data' / 'train.npz'); X, t = tr['X'], tr['times'].astype(str)
TS = pd.to_datetime(t, format='%Y%m%d%H')
trn = np.ones(len(t), bool) if a.full else np.asarray(TS < pd.to_datetime(FOLDS[a.fold], format='%Y%m%d%H') - pd.Timedelta(hours=24))
acc = np.zeros(tr['Y'].shape, np.float32)
for n in a.names:
    d = ROOT / 'train' / 'runs' / (f'full_{n}' if a.full else f'{n}_f{a.fold}')
    acc += Corrida12(d).predecir(X, t); print('maestro +', d.name, flush=True)
T = acc / len(a.names); T[~trn] = np.nan
out = ROOT / 'train' / 'runs' / f"{a.out}_f{'full' if a.full else a.fold}.npy"; np.save(out, T)
rm = np.sqrt(np.nanmean((T[trn] - tr['Y'][trn]) ** 2, axis=(0, 1, 2)))
print(out.name, f'· horas de trn {int(trn.sum())} · RMSE del maestro en su propio train (dentro de muestra)', rm.round(3))
