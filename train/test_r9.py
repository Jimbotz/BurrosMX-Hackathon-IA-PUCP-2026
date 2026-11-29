"""Chequeos de R9:  python train/test_r9.py"""
import sys
from pathlib import Path

import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modelo import static_feats  # noqa: E402
from modelo_r8 import build as build8  # noqa: E402
from modelo_r9 import build as build9, sx_feats  # noqa: E402

st = dict(np.load(ROOT / 'data' / 'static.npz'))
S = static_feats(st['dem'], True)
cfg = dict(feats=['vap', 'daily', 'wind'], lags=[-3, -2, -1, 0, 1, 2, 3], init=True, hour_onehot=True, width=48, rank_r6=32)

# 1) sin opciones R9, mismo modelo que R8 (con y sin orografía)
for kind in ('moe', 'operator', 'warp'):
    for oro in (False, True):
        c = dict(cfg, arch_r6=kind, oro_r8=oro)
        torch.manual_seed(0); a = build8(c, st, S).state_dict()
        torch.manual_seed(0); b = build9(c, st, S).state_dict()
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), (kind, oro)

# 2) Sx físico: cresta de 2000 m en la columna 25 (norte-sur); viento DEL ESTE (U < 0)
dem = np.zeros((70, 35), np.float32); dem[:, 24:27] = 2000.0
X = np.zeros((1, 17, 13, 4), np.float32); X[..., 2] = -5.0
F = sx_feats(X, dict(st, dem=dem))[0]
assert np.allclose(F[20:50, 20, 1], np.degrees(np.arctan(2000 / 12000)), atol=0.05), 'abrigo a sotavento = atan(desnivel/distancia)'
assert (F[20:50, 26, 1] < -5).all() and (F[20:50, 25, 1] <= 0).all(), 'la cresta debe estar expuesta'
assert np.abs(F[20:50, 30, 1]).max() < 1e-3, 'al este de la cresta (barlovento abierto) no hay abrigo'
assert np.allclose(F[..., 5], 5.0, atol=1e-3), 'velocidad'

# 3) formas con orografía + Sx + cabeza auxiliar
m = build9(dict(cfg, arch_r6='moe', oro_r8=True, sx_r9=True, aux_r9=0.3), st, S)
y = m(torch.randn(2, 8 * 13, 17, 13), torch.randn(2, 26), torch.randn(2, 4 + 5 + 6, 70, 35))
assert y.shape == (2, 70, 35, 4) and m.aux_pred().shape == (2, 70, 35, 8)
print('ok: R9 = R8 sin opciones nuevas; Sx abriga a sotavento y expone la cresta; formas correctas')
