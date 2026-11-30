"""
Promedio simple de varias corridas (p. ej. semillas de una misma configuración): score por fold con la métrica fija
oficial en horas Kaggle y, con --csv, la submission promediando los full_*/test_pred.npy. No ajusta pesos: no elige nada.

  python train/promedio.py --names r12_moe_unet_distill r13_moe_unet_distill_s1 r13_moe_unet_distill_s2 \
      --csv train/runs/submission_unet_distill_3semillas.csv
"""
import argparse
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; RUNS = ROOT / 'train' / 'runs'
FIX = np.array([25.360, 2.0652, 2.6776, 2.0876]); VARS = ['RH', 'T', 'U', 'V']
p = argparse.ArgumentParser(); p.add_argument('--names', nargs='+', required=True); p.add_argument('--csv'); a = p.parse_args()

tr = np.load(ROOT / 'data' / 'train.npz'); t = tr['times'].astype(str); Y = tr['Y']; pos = {k: i for i, k in enumerate(t)}
media = []
for f in (0, 1, 2):
    vt = np.load(RUNS / f'{a.names[0]}_f{f}' / 'val_times.npy').astype(str)
    idx = np.array([pos[k] for k in vt]); m = np.array([int(k[-2:]) % 3 == 0 for k in vt])
    sc = lambda P: (lambda r: (1 - (r / FIX).mean(), r))(np.sqrt(((P[m] - Y[idx][m]) ** 2).mean((0, 1, 2))))
    solos = [sc(np.load(RUNS / f'{n}_f{f}' / 'val_pred.npy'))[0] for n in a.names]
    s, r = sc(np.mean([np.load(RUNS / f'{n}_f{f}' / 'val_pred.npy') for n in a.names], 0)); media.append(s)
    print(f'F{f}: promedio {s:.4f} · solos {np.round(solos, 4).tolist()} (media {np.mean(solos):.4f}, desv {np.std(solos):.4f}) · RMSE', r.round(3).tolist())
print(f'media de folds del promedio: {np.mean(media):.4f}')

if a.csv:
    te = np.load(ROOT / 'data' / 'test.npz')['times'].astype(str); sample = pd.read_csv(ROOT / 'data' / 'sample_submission.csv')
    parts = sample.id.str.split('_', expand=True); ti = parts[0].map({k: i for i, k in enumerate(te)}).to_numpy()
    r_, c_ = parts[1].astype(int).to_numpy(), parts[2].astype(int).to_numpy()
    assert len(sample) == 646800 and not pd.isna(ti).any()
    P = np.mean([np.load(RUNS / f'full_{n}' / 'test_pred.npy') for n in a.names], 0); P[..., 0] = P[..., 0].clip(0, 100)
    df = sample.copy(); df[VARS] = P[ti.astype(int), r_, c_, :]; assert df[VARS].notna().all().all()
    df.to_csv(a.csv, index=False, float_format='%.5f'); print('CSV', len(df), a.csv)
