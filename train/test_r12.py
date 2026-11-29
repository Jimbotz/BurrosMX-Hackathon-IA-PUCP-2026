"""Chequeos de R12:  python train/test_r12.py"""
import sys
from pathlib import Path

import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modelo import coarse_feats, static_feats  # noqa: E402
from modelo_r9 import build as build9  # noqa: E402
from modelo_r12 import build as build12  # noqa: E402

st = dict(np.load(ROOT / 'data' / 'static.npz'))
S = static_feats(st['dem'], True)
cfg = dict(feats=['vap', 'daily', 'wind'], lags=[-3, -2, -1, 0, 1, 2, 3], init=True, hour_onehot=True, width=48, rank_r6=32)

# 1) sin opciones R12, mismo modelo que R9
for kind in ('moe', 'operator', 'warp', 'dilated', 'pyramid'):
    c = dict(cfg, arch_r6=kind)
    torch.manual_seed(0); a = build9(c, st, S).state_dict()
    torch.manual_seed(0); b = build12(c, st, S).state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), kind

# 2) compuestas físicas: rotación sólida antihoraria (U = −y, V = x) -> vorticidad = 2/escala, divergencia 0;
#    T sube hacia el este y el viento sopla hacia el este -> advección fría (negativa)
r, c = np.meshgrid(np.arange(17), np.arange(13), indexing='ij'); x, y = (c - 6) * 27.4e3, -(r - 8) * 27.8e3
X = np.zeros((1, 17, 13, 4), np.float32); X[..., 0] = 50; X[..., 1] = 280; X[..., 2] = -y * 1e-5; X[..., 3] = x * 1e-5
f = coarse_feats(X, ['2024010100'], ['fis'])[0, 2:-2, 2:-2, 4:]
assert np.allclose(f[..., 2], 2.0, atol=1e-3) and np.abs(f[..., 3]).max() < 1e-3, 'vorticidad/divergencia'
X2 = np.zeros((1, 17, 13, 4), np.float32); X2[..., 0] = 50; X2[..., 1] = 280 + x / 27.4e3; X2[..., 2] = 5
adv = coarse_feats(X2, ['2024010100'], ['fis'])[0, :, :, 8]
assert np.allclose(adv, -5 / 27.4e3 * 3600, rtol=1e-3), 'advección de T (K/h)'
assert coarse_feats(np.broadcast_to(np.float32([50, 280, 0, 0]), (1, 17, 13, 4)).copy(), ['2024010100'], ['fis']).shape[-1] == 11

# 3) formas: profunda plana, U-Net y embebido (con warp y aux para revisar stem/flujo/gancho)
for extra in (dict(deep_r12='flat', depth_r12=8), dict(deep_r12='unet'), dict(emb_r12=16), dict(deep_r12='unet', emb_r12=8, aux_r9=.3)):
    for kind in ('moe', 'warp'):
        m = build12(dict(cfg, arch_r6=kind, **extra), st, S)
        y = m(torch.randn(2, 8 * 13, 17, 13), torch.randn(2, 26), torch.randn(2, 4, 70, 35))
        assert y.shape == (2, 70, 35, 4), (extra, kind)
        if extra.get('aux_r9'): assert m.aux_pred().shape == (2, 70, 35, 8)
print('ok: R12 = R9 sin opciones nuevas; vorticidad, divergencia y advección con signo físico; formas correctas')
