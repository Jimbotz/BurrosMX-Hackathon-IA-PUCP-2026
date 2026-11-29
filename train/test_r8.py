"""Chequeos de R8:  python train/test_r8.py"""
import sys
from pathlib import Path

import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modelo import static_feats  # noqa: E402
from modelo_r7 import build as build7  # noqa: E402
from modelo_r8 import build as build8, oro_feats  # noqa: E402

st = dict(np.load(ROOT / 'data' / 'static.npz'))
S = static_feats(st['dem'], True)
cfg = dict(feats=['vap', 'daily', 'wind'], lags=[-3, -2, -1, 0, 1, 2, 3], init=True, hour_onehot=True, width=48,
           arch_r6='moe', rank_r6=32)

# 1) sin opciones R8, mismo modelo (mismos pesos iniciales) que R7
for kind in ('moe', 'operator', 'warp'):
    torch.manual_seed(0); m7 = build7(dict(cfg, arch_r6=kind), st, S)
    torch.manual_seed(0); m8 = build8(dict(cfg, arch_r6=kind), st, S)
    s7, s8 = m7.state_dict(), m8.state_dict()
    assert s7.keys() == s8.keys() and all(torch.equal(s7[k], s8[k]) for k in s7), kind

# 2) orientación: viento del oeste (U>0) contra relieve que sube al este -> ascenso positivo
dem = np.tile(np.linspace(0, 3000, 35, dtype=np.float32), (70, 1))
X = np.zeros((1, 17, 13, 4), np.float32); X[..., 2] = 5.0                # U = 5 m/s, V = 0
O = oro_feats(X, dict(st, dem=dem))
assert (O[0, 10:60, 5:30, 0] > 0).all() and (O[0, 10:60, 5:30, 3] > 4).all(), 'signo del ascenso orográfico'
X[..., 2], X[..., 3] = 0.0, 5.0                                           # V = 5 (hacia el norte): paralelo a la curva de nivel
O = oro_feats(X, dict(st, dem=dem))
assert np.abs(O[0, 10:60, 5:30, 0]).max() < 1e-3 and (O[0, 10:60, 5:30, 4] > 4).all(), 'componente a lo largo de la curva de nivel'

# 3) forma con canales orográficos
m = build8(dict(cfg, oro_r8=True), st, S)
y = m(torch.randn(2, 8 * 13, 17, 13), torch.randn(2, 26), torch.randn(2, 4 + 5, 70, 35))
assert y.shape == (2, 70, 35, 4)
print('ok: R8 = R7 sin opciones nuevas; orientación orográfica correcta; formas correctas')
