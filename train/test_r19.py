"""Check geographic directions and the matched FlowTerrain initialization."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modelo import static_feats
from modelo_r14 import build
from modelo_r19 import FlowTerrain


def main():
    torch.set_num_threads(2)
    st = dict(gfs_lats=np.linspace(-7.25, -11.25, 17), gfs_lons=np.linspace(-79, -76, 13),
              wrf_lats=np.linspace(-10.26, -8.4, 70), wrf_lons=np.linspace(-78.03, -77.1, 35),
              dem=np.tile(np.linspace(0., 2000., 35, dtype=np.float32), (70, 1)))
    head = FlowTerrain(8, st, aligned=True)
    winds = torch.zeros(3, 2, 70, 35)
    winds[0, 0] = 3
    winds[1, 1] = 3
    parallel, cross, _ = head.frame(winds)
    torch.testing.assert_close(parallel[:, 35, 17], torch.tensor([[1., 0.], [0., 1.], [1., 0.]]))
    torch.testing.assert_close(cross[:, 35, 17], torch.tensor([[0., 1.], [-1., 0.], [0., 1.]]))
    terrain, available = head.terrain_along(parallel, cross)
    assert terrain[0, 0, 35, 17] < 0 < terrain[0, 3, 35, 17]
    assert abs(terrain[1, 0, 35, 17]) < 1e-6 and terrain[1, 6, 35, 17] < 0
    assert not available[0, 0, 35, 0] and terrain[0, 0, 35, 0] == 0

    nonplanar_dem = st['dem'] + np.random.default_rng(19).normal(0, 80, st['dem'].shape)
    static = static_feats(nonplanar_dem, True)
    cfg = dict(feats=['vap', 'daily', 'wind'], lags=[-3, 0, 3], init=True,
               hour_onehot=True, width=8, arch_r6='warp')
    models = []
    for mode in ('none', 'fixed', 'aligned'):
        torch.manual_seed(19)
        models.append(build(dict(cfg, terrain_flow=mode), st, static))
    base, fixed, aligned = models
    assert sum(p.numel() for p in fixed.parameters()) == sum(p.numel() for p in aligned.parameters())
    lo, hour, hi = torch.randn(3, base.L*base.C, 17, 13), torch.randn(3, 26), torch.randn(3, 4, 70, 35)
    extra = torch.cat((hi, winds, torch.ones_like(winds)), dim=1)
    expected = base(lo, hour, hi)
    torch.testing.assert_close(fixed(lo, hour, extra), expected, rtol=0., atol=0.)
    pred = aligned(lo, hour, extra)
    torch.testing.assert_close(pred, expected, rtol=0., atol=0.)
    (pred[..., 2:] - 1).square().mean().backward()
    grad = aligned.flow_head.head[-1].weight.grad
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad)
    print('R19 OK: ejes geográficos, bordes, calma, control y gradientes.')


if __name__ == '__main__':
    main()
