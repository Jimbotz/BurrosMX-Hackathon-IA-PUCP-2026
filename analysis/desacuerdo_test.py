# Desacuerdo de cada modelo con el promedio del pool R6aprox: en F0 (validación, con etiquetas) y en el test (sin etiquetas).
# Si un modelo se aleja mucho más del pool en el test que en F0, está extrapolando distinto en el régimen de julio.
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # raíz del repo
R = ROOT / 'train/runs'; FIX = np.array([25.360, 2.0652, 2.6776, 2.0876])
POOL = ['n_ridge', 'n_ridge_closer', 'n_climwind', 'r6_operator_long', 'r6_dilated', 'r6_warp_s9', 'r6_pyramid_s9', 'r6_warp', 'r6_day64', 'r6_moe_day', 'r6_operator64', 'r6_pyramid_day', 'r8_moe_ctrl']
def mean(paths):
    acc = None
    for p in paths:
        x = np.load(p).astype(np.float64); acc = x if acc is None else acc + x
    return acc / len(paths)
refv = mean([R / f'{n}_f0/val_pred.npy' for n in POOL]); reft = mean([R / f'full_{n}/test_pred.npy' for n in POOL])
tr = np.load(ROOT / 'data/train.npz'); t = tr['times'].astype(str); pos = {k: i for i, k in enumerate(t)}
vt = np.load(R / 'r8_moe_ctrl_f0/val_times.npy').astype(str); Y = tr['Y'][[pos[k] for k in vt]]
d = lambda a, b: np.sqrt(((a - b) ** 2).mean((0, 1, 2)))
print(f"{'modelo':28s} {'err F0':>7s} {'desac F0':>8s} {'desac test':>10s} {'test/F0':>7s}  sesgo test vs pool (RH T U V)   |V| test modelo/pool")
sp = np.hypot(reft[..., 2], reft[..., 3]).mean()
for name, ns in [('r8_moe_ctrl', ['r8_moe_ctrl']), ('r6_operator_long', ['r6_operator_long']), ('n_ridge', ['n_ridge']),
                 ('r10_moe_distill', ['r10_moe_distill']), ('r11_moe_distill_a3', ['r11_moe_distill_a3']), ('r11_dilated_distill', ['r11_dilated_distill']),
                 ('r12_moe_unet (sin destilar)', ['r12_moe_unet']), ('r12_moe_deep_distill', ['r12_moe_deep_distill']), ('r12_moe_fis_distill', ['r12_moe_fis_distill']),
                 ('unet_distill x3 semillas', ['r12_moe_unet_distill', 'r13_moe_unet_distill_s1', 'r13_moe_unet_distill_s2'])]:
    v = mean([R / f'{n}_f0/val_pred.npy' for n in ns]); te = mean([R / f'full_{n}/test_pred.npy' for n in ns])
    e = 1 - (d(v, Y) / FIX).mean(); dv = (d(v, refv) / FIX).mean(); dt = (d(te, reft) / FIX).mean()
    b = (te - reft).mean((0, 1, 2)); s = np.hypot(te[..., 2], te[..., 3]).mean() / sp
    print(f'{name:28s} {e:7.4f} {dv:8.4f} {dt:10.4f} {dt / dv:7.2f}  {np.round(b, 3).tolist()}   {s:.3f}')
