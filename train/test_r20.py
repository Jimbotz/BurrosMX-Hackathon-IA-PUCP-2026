"""Physical and gradient checks for the vapor pressure decoder."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modelo_r20 import decode_humidity, humidity_extra


def main():
    base = np.array([60., 293.15, 3., -2.], dtype=np.float32).reshape(1, 1, 1, 4)
    physical = torch.from_numpy(humidity_extra(base, [12., 2., 1., 1.]))
    pred = torch.zeros_like(physical, requires_grad=True)
    decoded = decode_humidity(pred, physical[..., :2], physical[..., 2:])
    torch.testing.assert_close(decoded, pred, rtol=0, atol=2e-6)
    decoded[..., 0].sum().backward()
    assert pred.grad[..., 0] > 0 and pred.grad[..., 1] < 0
    assert torch.isfinite(pred.grad).all() and not torch.count_nonzero(pred.grad[..., 2:])
    print('Presión de vapor: referencia, signos y gradientes verificados.')


if __name__ == '__main__':
    main()
