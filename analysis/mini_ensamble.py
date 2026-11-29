"""
Mini-ensamble para medir diversidad de configuraciones nuevas frente a un control, con el protocolo de la línea
R3–R7: se eligen pesos por variable con F2+F1 (selección greedy de Caruana, con reemplazo) y se reporta F0.
Métrica fija oficial, solo horas Kaggle. Solo usa runs de esta máquina (val_pred.npy + val_times.npy).

  python analysis/mini_ensamble.py r8_moe_ctrl r8_moe_oro r8_moe_oro_wind ...
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; RUNS = ROOT / 'train' / 'runs'
FIX = np.array([25.360, 2.0652, 2.6776, 2.0876]); V = ['RH', 'T', 'U', 'V']
names = sys.argv[1:]
tr = np.load(ROOT / 'data' / 'train.npz'); pos = {k: i for i, k in enumerate(tr['times'].astype(str))}
Y, P = {}, {}
for f in (0, 1, 2):
    vt = np.load(RUNS / f'{names[0]}_f{f}' / 'val_times.npy').astype(str); m = np.array([int(k[-2:]) % 3 == 0 for k in vt])
    Y[f] = tr['Y'][[pos[k] for k in vt]][m]
    for n in names:
        assert (np.load(RUNS / f'{n}_f{f}' / 'val_times.npy').astype(str) == vt).all(), f'tiempos distintos {n} f{f}'
        P[n, f] = np.load(RUNS / f'{n}_f{f}' / 'val_pred.npy')[m]


def mse(pred, f, j): return float(((pred[..., j] - Y[f][..., j]) ** 2).mean())
def score(preds_by_var, f): return 1 - np.mean([np.sqrt(mse(preds_by_var[j], f, j)) / FIX[j] for j in range(4)])


def blend(sel, f): return np.mean([P[n, f] for n in sel], 0)


chosen = []
for j in range(4):   # greedy por variable sobre F2+F1 (MSE sumado de ambos folds)
    sel, best = [], np.inf
    for _ in range(12):
        cand = {n: sum(mse(blend(sel + [n], f), f, j) for f in (1, 2)) for n in names}
        n, s = min(cand.items(), key=lambda kv: kv[1])
        if s >= best - 1e-6: break
        sel.append(n); best = s
    chosen.append(sel)
for f in (0, 1, 2):
    ens = score([blend(chosen[j], f) for j in range(4)], f)
    ctrl = score([P[names[0], f]] * 4, f)
    print(f'F{f}: control {ctrl:.4f} · ensamble {ens:.4f} · delta {ens - ctrl:+.4f}' + ('   <- F0 no se usó para elegir' if f == 0 else ''))
for j, v in enumerate(V):
    print(f'  {v}: ' + ', '.join(f'{n}×{k}' for n, k in Counter(chosen[j]).items()))
