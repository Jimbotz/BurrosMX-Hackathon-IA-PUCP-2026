"""Check westward look-back along eastward flow and missing-history masks."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modelo import gfs_history, coarse_feats


def main():
    torch.set_num_threads(2)
    values = np.zeros((3, 17, 13, 4), dtype=np.float32)
    values[..., 0] = np.arange(13)
    values[..., 2] = 27400 / (3 * 3600)
    times = np.array(['2024050100', '2024050103', '2024050106'])
    fixed = gfs_history(values, times, upstream=False)
    advected = gfs_history(values, times, upstream=True)
    assert advected.shape == fixed.shape == (3, 17, 13, 10)
    assert not advected[0].any() and not advected[2, 8, 0].any()
    np.testing.assert_allclose(advected[2, 8, 6, [0, 4, 5, 9]], [-1, 1, -2, 1], atol=2e-6)
    np.testing.assert_allclose(fixed[2, 8, 6, [0, 4, 5, 9]], [0, 1, 0, 1], atol=2e-6)
    assert coarse_feats(values, times, ['wind', 'upstream']).shape[-1] == 17
    print('Historial GFS: desplazamiento, grilla y bordes verificados.')


if __name__ == '__main__':
    main()
