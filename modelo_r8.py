"""R8: interacción viento × relieve (variables orográficas) y relieve ampliado, sobre las familias R6/R7.

Hipótesis: el viento a 10 m del WRF y la humedad responden al producto entre el flujo de gran escala
y la pendiente del terreno (ascenso forzado, canalización, bloqueo). Una CNN no construye esos
productos fácilmente desde canales separados, así que se los damos explícitos a 3 km:
  - ascenso orográfico w_k = U·∂h/∂x + V·∂h/∂y con el relieve suavizado a 3, 15 y 33 km (k = 1, 5, 11 celdas)
  - viento GFS hacia arriba de la ladera y a lo largo de la curva de nivel (relieve suavizado a 15 km)
U, V: GFS interpolado a 3 km en la hora t. Es solo GFS: el producto lo puede calcular igual.

Mismo contrato que R6/R7. Con --oro_r8 y --terrain_r8 apagados, el modelo es idéntico a Research7.
`Corrida8` reproduce la inferencia completa desde el GFS crudo (producto y verificación de paridad).
"""
import json
from pathlib import Path

import numpy as np, torch
from torch import nn

from modelo import coarse_feats, grid, interp, hour, hour_feats
from modelo_r6 import normalized_context  # noqa: F401  (lo reexporta para exp_r8)
from modelo_r7 import Research7

ROOT = Path(__file__).resolve().parent
DX = 3000.0          # metros entre celdas WRF
N_ORO = 5


def _box(z, k):
    if k == 1: return z
    zp = np.pad(z, k // 2, mode='edge')
    return np.mean([zp[i:i + z.shape[0], j:j + z.shape[1]] for i in range(k) for j in range(k)], 0)


def _maxf(z, k):
    zp = np.pad(z, k // 2, mode='edge')
    return np.max([zp[i:i + z.shape[0], j:j + z.shape[1]] for i in range(k) for j in range(k)], 0)


def _lap(z):
    zp = np.pad(z, 1, mode='edge')
    return zp[:-2, 1:-1] + zp[2:, 1:-1] + zp[1:-1, :-2] + zp[1:-1, 2:] - 4 * z


def _grad(z):  # fila 0 = sur, columna 0 = oeste: eje 0 crece al norte (V), eje 1 al este (U)
    gy, gx = np.gradient(z, DX)
    return gx, gy


def terrain_plus(dem):
    """Relieve extra estático (7 canales, normalizados): curvatura a 9 y 27 km, profundidad de valle
    respecto del máximo a 27 y 63 km, pendiente y orientación (x, y) del relieve suavizado a 33 km."""
    dem = dem.astype(np.float32)
    gx, gy = _grad(_box(dem, 11)); slope = np.hypot(gx, gy) + 1e-6
    T = np.stack([_lap(_box(dem, 3)), _lap(_box(dem, 9)), _maxf(dem, 9) - dem, _maxf(dem, 21) - dem,
                  slope, gx / slope, gy / slope])
    return ((T - T.mean((1, 2), keepdims=True)) / (T.std((1, 2), keepdims=True) + 1e-6)).astype(np.float32)


def oro_feats(X, st):
    """GFS (n,17,13,4) -> (n,70,35,5): interacción del viento del GFS en t con el relieve (unidades m/s)."""
    I = interp(np.asarray(X, np.float32), grid(st)); U, V = I[..., 2], I[..., 3]
    dem = st['dem'].astype(np.float32)
    g = [_grad(_box(dem, k)) for k in (1, 5, 11)]
    w = [U * gx + V * gy for gx, gy in g]
    gx, gy = g[1]; mag = np.hypot(gx, gy) + 1e-4
    return np.stack(w + [(U * gx + V * gy) / mag, (-U * gy + V * gx) / mag], -1).astype(np.float32)


class Research8(Research7):
    """Research7 + canales orográficos a 3 km junto a la base. Los módulos nuevos se crean al final,
    así la inicialización de los demás no cambia."""
    def __init__(self, cfg, st, S):
        super().__init__(cfg, st, S)
        self.n_oro = N_ORO if cfg.get('oro_r8') else 0
        if self.n_oro:
            nh = 26 if cfg.get('hour_onehot') else 2
            cin = self.w + 4 + self.n_oro + self.S.shape[1] + nh
            self.stem = nn.Conv2d(cin, self.w, 1)
            if self.kind == 'warp':
                self.flow = nn.Sequential(nn.Conv2d(cin, self.w, 3, padding=1), nn.GELU(), nn.Conv2d(self.w, 2, 3, padding=1))
                nn.init.zeros_(self.flow[-1].weight); nn.init.zeros_(self.flow[-1].bias)
    # forward heredado: concatena `hi` (base normalizada + canales orográficos) tal cual


def build(cfg, st, S): return Research8(cfg, st, S)


class Corrida8:
    """Un modelo R6/R7/R8 entrenado con exp_r8 (args.json, stats.npz, model.pt), listo para predecir desde GFS crudo."""
    def __init__(self, carpeta, st=None, dev=None):
        carpeta = Path(carpeta)
        self.cfg = json.loads((carpeta / 'args.json').read_text())
        self.st = dict(st if st is not None else np.load(ROOT / 'data' / 'static.npz'))
        self.s = dict(np.load(carpeta / 'stats.npz'))
        self.dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = self._build(self.cfg, self.st, self.s['static']).to(self.dev)
        self.net.load_state_dict(torch.load(carpeta / 'model.pt', map_location=self.dev)); self.net.eval()

    @staticmethod
    def _build(cfg, st, S): return build(cfg, st, S)

    def _hi_extra(self, X): return []   # canales extra a 3 km después de la orografía (R9+)

    def _hi_time_extra(self, times): return []

    def _hi_base_extra(self, base): return []

    def predecir(self, X, t, bs=8):
        c, s, t = self.cfg, self.s, np.asarray(t).astype(str)
        W = normalized_context(coarse_feats(X, t, c['feats']), t, c, s['mu_x'], s['sd_x'])
        lo = torch.tensor(W, dtype=torch.float32).permute(0, 1, 4, 2, 3).flatten(1, 2)
        hh = torch.tensor(hour_feats(t, c.get('hour_onehot')))
        base = s['base'][hour(t)] + (interp(X, grid(self.st)) if c['base'] == 'interp' else 0)
        hi = (base - s['mu_y']) / s['sd_y']
        if c.get('oro_r8'): hi = np.concatenate([hi, (oro_feats(X, self.st) - s['mu_o']) / s['sd_o']], -1)
        for e in self._hi_extra(X): hi = np.concatenate([hi, e], -1)
        for e in self._hi_time_extra(t): hi = np.concatenate([hi, e], -1)
        for e in self._hi_base_extra(base): hi = np.concatenate([hi, e], -1)
        hi = torch.tensor(hi, dtype=torch.float32).permute(0, 3, 1, 2)
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                out.append(self.net(lo[i:i + bs].to(self.dev), hh[i:i + bs].to(self.dev), hi[i:i + bs].to(self.dev)).float().cpu().numpy())
        P = base + np.concatenate(out) * s['scale']
        P[..., 0] = P[..., 0].clip(0, 100)
        return P.astype(np.float32)
