"""R9: exposición/abrigo no local del relieve según el flujo (índice Sx de Winstral) y cabeza auxiliar temporal.

Sx (Winstral et al.): para cada celda y la dirección DE DONDE viene el viento, el ángulo máximo (grados) hacia el
terreno a barlovento dentro de una distancia. Sx > 0: celda abrigada (hay relieve más alto río arriba);
Sx < 0: celda expuesta (cresta). Se precalcula para 16 direcciones y 3 distancias (6, 15 y 30 km) y, para cada
hora, se interpola según la dirección del viento GFS (interpolado a 3 km) en t. Canales (6):
  Sx a 6, 15, 30 km · Sx a sotavento a 15 km · velocidad GFS × Sx(15 km) · velocidad GFS.
Solo usa GFS y relieve: el producto lo calcula igual.
"""
import numpy as np, torch
from torch import nn

from modelo import grid, interp
from modelo_r8 import Research8, Corrida8, DX

N_SX = 6
DIRS = 16
DISTS = (2, 5, 10)          # celdas (6, 15 y 30 km)


def _sx_tabla(dem):
    """(DIRS, len(DISTS), 70, 35): Sx en grados para viento que viene desde el ángulo k·360/DIRS (0 = norte)."""
    dem = dem.astype(np.float32); H, W = dem.shape
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    T = np.zeros((DIRS, len(DISTS), H, W), np.float32)
    for k in range(DIRS):
        a = np.radians(k * 360 / DIRS)
        di, dj = np.cos(a), np.sin(a)          # hacia donde está el barlovento: norte = +fila, este = +columna
        best = np.full((H, W), -90.0, np.float32); paso = 0.5
        for s in np.arange(paso, max(DISTS) + 1e-6, paso):
            pi = np.clip(ii + di * s, 0, H - 1); pj = np.clip(jj + dj * s, 0, W - 1)
            i0, j0 = np.floor(pi).astype(int), np.floor(pj).astype(int); i1, j1 = np.minimum(i0 + 1, H - 1), np.minimum(j0 + 1, W - 1)
            fi, fj = pi - i0, pj - j0
            z = (dem[i0, j0] * (1 - fi) * (1 - fj) + dem[i1, j0] * fi * (1 - fj) + dem[i0, j1] * (1 - fi) * fj + dem[i1, j1] * fi * fj)
            best = np.maximum(best, np.degrees(np.arctan((z - dem) / (s * DX))))
            for d_i, d in enumerate(DISTS):
                if abs(s - d) < 1e-6: T[k, d_i] = best
    return T


_CACHE = {}


def sx_feats(X, st):
    """GFS (n,17,13,4) -> (n,70,35,6). Interpola la tabla Sx según la dirección del viento GFS en cada celda."""
    key = id(st['dem'])
    if key not in _CACHE: _CACHE[key] = _sx_tabla(st['dem'])
    T = _CACHE[key]
    I = interp(np.asarray(X, np.float32), grid(st)); U, V = I[..., 2], I[..., 3]
    frm = (np.degrees(np.arctan2(-U, -V)) + 360) % 360          # dirección meteorológica: DE DONDE viene
    x = frm / (360 / DIRS); k0 = np.floor(x).astype(int) % DIRS; k1 = (k0 + 1) % DIRS; w = (x - np.floor(x))[..., None]
    ii, jj = np.meshgrid(np.arange(70), np.arange(35), indexing='ij')
    up = T[k0, :, ii, jj] * (1 - w) + T[k1, :, ii, jj] * w        # (n,70,35,3) barlovento
    kd0, kd1 = (k0 + DIRS // 2) % DIRS, (k1 + DIRS // 2) % DIRS
    down = T[kd0, 1, ii, jj] * (1 - w[..., 0]) + T[kd1, 1, ii, jj] * w[..., 0]   # sotavento a 15 km
    spd = np.hypot(U, V)
    return np.concatenate([up, down[..., None], (spd * up[..., 1])[..., None], spd[..., None]], -1).astype(np.float32)


class Research9(Research8):
    """Research8 + canales Sx junto a la base y cabeza auxiliar temporal (t−1, t+1). Módulos nuevos al final."""
    def __init__(self, cfg, st, S):
        super().__init__(cfg, st, S)
        self.n_sx = N_SX if cfg.get('sx_r9') else 0
        if self.n_sx:
            nh = 26 if cfg.get('hour_onehot') else 2
            cin = self.w + 4 + self.n_oro + self.n_sx + self.S.shape[1] + nh
            self.stem = nn.Conv2d(cin, self.w, 1)
            if self.kind == 'warp':
                self.flow = nn.Sequential(nn.Conv2d(cin, self.w, 3, padding=1), nn.GELU(), nn.Conv2d(self.w, 2, 3, padding=1))
                nn.init.zeros_(self.flow[-1].weight); nn.init.zeros_(self.flow[-1].bias)
        if cfg.get('aux_r9', 0) > 0:   # predice la anomalía de t−1 y t+1 desde las características latentes de t
            self.aux = nn.Conv2d(self.w, 8, 1)
            self._z = None
            self.blocks.register_forward_hook(lambda m, i, o: setattr(self, '_z', o))

    def aux_pred(self):  # (B,70,35,8) = [t−1 (4), t+1 (4)], solo en entrenamiento
        return self.aux(self._z).permute(0, 2, 3, 1)


def build(cfg, st, S): return Research9(cfg, st, S)


class Corrida9(Corrida8):
    """Inferencia de producto para modelos R6–R9 entrenados con exp_r9 (orden de canales: base, orografía, Sx)."""
    @staticmethod
    def _build(cfg, st, S): return build(cfg, st, S)

    def _hi_extra(self, X):
        return [(sx_feats(X, self.st) - self.s['mu_s']) / self.s['sd_s']] if self.cfg.get('sx_r9') else []
