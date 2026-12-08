# ¿La ventaja del promedio (pool) sobre un modelo solo crece en las horas parecidas al test (viento GFS fuerte del este)?
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # raíz del repo
R = ROOT / 'train/runs'; FIX = np.array([25.360, 2.0652, 2.6776, 2.0876])
POOL = ['n_ridge', 'n_ridge_closer', 'n_climwind', 'r6_operator_long', 'r6_dilated', 'r6_warp_s9', 'r6_pyramid_s9', 'r6_warp', 'r6_day64', 'r6_moe_day', 'r6_operator64', 'r6_pyramid_day', 'r8_moe_ctrl']
tr = np.load(ROOT / 'data/train.npz'); te = np.load(ROOT / 'data/test.npz'); t = tr['times'].astype(str); pos = {k: i for i, k in enumerate(t)}
c = lambda X: (X[:, 6:11, 4:9, 2].mean((1, 2)), X[:, 6:11, 4:9, 3].mean((1, 2)))
gu, gv = c(tr['X']); q = np.quantile(np.hypot(gu, gv), 2 / 3); tu, tv = c(te['X'])
print(f"test: {np.mean((np.hypot(tu, tv) > q) & (tu < 0)):.0%} de horas 'tipo test' (fuerte > {q:.1f} m/s y del este) · train: {np.mean((np.hypot(gu, gv) > q) & (gu < 0)):.0%}")
def mean(ps): return sum(np.load(p).astype(np.float64) for p in ps) / len(ps)
for f in (0, 1):
    vt = np.load(R / f'r8_moe_ctrl_f{f}/val_times.npy').astype(str); idx = np.array([pos[k] for k in vt]); Y = tr['Y'][idx]
    k = np.array([int(s[-2:]) % 3 == 0 for s in vt]); like = (np.hypot(gu[idx], gv[idx]) > q) & (gu[idx] < 0)
    sc = lambda P, m: 1 - (np.sqrt(((P[m] - Y[m]) ** 2).mean((0, 1, 2))) / FIX).mean()
    M = {'pool R6aprox (13, promedio)': mean([R / f'{n}_f{f}/val_pred.npy' for n in POOL]),
         'unet_distill x3': mean([R / f'{n}_f{f}/val_pred.npy' for n in ['r12_moe_unet_distill', 'r13_moe_unet_distill_s1', 'r13_moe_unet_distill_s2']]),
         'r11_moe_distill_a3': mean([R / f'r11_moe_distill_a3_f{f}/val_pred.npy']), 'r8_moe_ctrl': mean([R / f'r8_moe_ctrl_f{f}/val_pred.npy'])}
    print(f'F{f}: horas Kaggle {k.sum()} · tipo test {(k & like).sum()} ({(k & like).mean() / k.mean():.0%}) · resto {(k & ~like).sum()}')
    for n, P in M.items(): print(f'   {n:28s} todas {sc(P, k):.4f} · tipo test {sc(P, k & like):.4f} · resto {sc(P, k & ~like):.4f}')
