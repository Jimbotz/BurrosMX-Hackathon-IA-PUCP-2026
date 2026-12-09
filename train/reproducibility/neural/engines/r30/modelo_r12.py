"""R12: más profundidad a 3 km y embebido por ubicación. Módulos nuevos al final: sin opciones R12, igual a R9.

  --deep_r12 flat   la etapa fina (3 bloques 3x3) pasa a `depth_r12` bloques ConvNeXt (depthwise 7x7 = 21 km, MLP 4x)
  --deep_r12 unet   U-Net ConvNeXt a 70x35, 35x18 y 18x9 (anchos w, 2w, 4w): el nivel grueso ve todo el dominio
  --emb_r12 K       K canales aprendidos por celda junto a la base: cómo responde ESE valle al flujo, no solo su sesgo
Las compuestas físicas del GFS (--feats fis) están en modelo.coarse_feats.
"""
import torch
from torch import nn
import torch.nn.functional as F

from modelo_r9 import Research9, Corrida9


class CNX(nn.Module):
    def __init__(self, w, k=7):
        super().__init__(); self.dw = nn.Conv2d(w, w, k, padding=k // 2, groups=w); self.n = nn.GroupNorm(1, w)
        self.mlp = nn.Sequential(nn.Conv2d(w, 4 * w, 1), nn.GELU(), nn.Conv2d(4 * w, w, 1)); self.g = nn.Parameter(torch.full((w, 1, 1), .1))

    def forward(self, x): return x + self.g * self.mlp(self.n(self.dw(x)))


class UDeep(nn.Module):
    def __init__(self, w, n=(2, 2, 4)):
        super().__init__(); ws = (w, 2 * w, 4 * w)
        self.enc = nn.ModuleList([nn.Sequential(*[CNX(c) for _ in range(k)]) for c, k in zip(ws, n)])
        self.down = nn.ModuleList([nn.Conv2d(ws[i], ws[i + 1], 1) for i in range(2)])
        self.up = nn.ModuleList([nn.Conv2d(ws[i + 1], ws[i], 1) for i in range(2)])
        self.dec = nn.ModuleList([CNX(ws[i]) for i in range(2)])

    def forward(self, x):
        sk = []
        for i in range(3):
            if i: x = self.down[i - 1](F.avg_pool2d(x, 2, ceil_mode=True))
            x = self.enc[i](x); sk.append(x)
        for i in (1, 0):
            x = self.dec[i](self.up[i](F.interpolate(x, size=sk[i].shape[-2:], mode='bilinear', align_corners=False)) + sk[i])
        return x


class Research12(Research9):
    def __init__(self, cfg, st, S):
        super().__init__(cfg, st, S); w = self.w
        if cfg.get('deep_r12'):
            self.blocks = UDeep(w) if cfg['deep_r12'] == 'unet' else nn.Sequential(*[CNX(w) for _ in range(cfg.get('depth_r12', 8))])
            if cfg.get('aux_r9', 0) > 0: self.blocks.register_forward_hook(lambda m, i, o: setattr(self, '_z', o))
        k = cfg.get('emb_r12', 0); self.emb = None
        if k:
            self.emb = nn.Parameter(torch.randn(1, k, 70, 35) * .1)
            cin = self.stem.in_channels + k; self.stem = nn.Conv2d(cin, w, 1)
            if self.kind == 'warp':
                self.flow = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 2, 3, padding=1))
                nn.init.zeros_(self.flow[-1].weight); nn.init.zeros_(self.flow[-1].bias)

    def forward(self, lo, hh, hi):
        if self.emb is not None: hi = torch.cat([hi, self.emb.expand(hi.shape[0], -1, -1, -1).to(hi.dtype)], 1)
        return super().forward(lo, hh, hi)


def build(cfg, st, S): return Research12(cfg, st, S)


class Corrida12(Corrida9):
    """Inferencia de producto para modelos R6–R12 (con opciones R12 apagadas es Corrida9)."""
    @staticmethod
    def _build(cfg, st, S): return build(cfg, st, S)
