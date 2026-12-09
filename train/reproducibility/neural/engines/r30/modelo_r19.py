"""Wind residuals with terrain sampled relative to the local GFS flow."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FlowTerrain(nn.Module):
    """Use the same terrain stencil in fixed or flow-oriented coordinates."""

    def __init__(self, channels, static, aligned):
        super().__init__()
        self.aligned = aligned
        lat, lon = static['wrf_lats'], static['wrf_lons']
        height, width = static['dem'].shape
        yy, xx = np.meshgrid(np.linspace(-1, 1, height), np.linspace(-1, 1, width), indexing='ij')
        extent = [111.2 * np.cos(np.deg2rad(lat.mean())) * (lon[-1] - lon[0]),
                  111.2 * (lat[-1] - lat[0])]
        if min(abs(km) for km in extent) < 1e-6:
            raise ValueError('La grilla de relieve debe cubrir ambas direcciones geográficas')

        # These tensors are derived from static.npz on reload, so checkpoints remain compact.
        self.register_buffer('terrain', torch.tensor(static['dem'], dtype=torch.float32)[None, None] / 2000,
                             persistent=False)
        self.register_buffer('grid', torch.tensor(np.stack((xx, yy), -1), dtype=torch.float32), persistent=False)
        self.register_buffer('km_to_grid', torch.tensor([2 / km for km in extent], dtype=torch.float32),
                             persistent=False)
        self.register_buffer('distances', torch.tensor([9., 27., 54.]), persistent=False)
        self.head = nn.Sequential(nn.Conv2d(channels + 27, channels // 2, 1), nn.GELU(),
                                  nn.Conv2d(channels // 2, 2, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def frame(self, wind):
        direction = wind.movedim(1, -1)
        speed = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        east = torch.stack((torch.ones_like(speed[..., 0]), torch.zeros_like(speed[..., 0])), -1)
        parallel = torch.where(speed >= .25, direction / speed.clamp_min(.25), east) if self.aligned else east
        across = torch.stack((-parallel[..., 1], parallel[..., 0]), -1)
        return parallel, across, speed

    def terrain_along(self, parallel, across):
        batch, height, width, _ = parallel.shape
        rays = torch.stack((-parallel, parallel, across, -across), -2)
        offsets = rays.unsqueeze(-2) * self.distances.view(1, 1, 1, 1, 3, 1)
        locations = self.grid[None, :, :, None, None, :] + offsets * self.km_to_grid
        valid = (locations.abs() <= 1).all(-1)
        sampled = F.grid_sample(self.terrain.expand(batch, -1, -1, -1),
                                locations.reshape(batch, height, width * 12, 2), align_corners=True)
        sampled = sampled.reshape(batch, height, width, 4, 3)
        difference = (sampled - self.terrain[0, 0, :, :, None, None]) * valid
        return difference.flatten(-2).movedim(-1, 1), valid.flatten(-2).movedim(-1, 1)

    def forward(self, latent, wind):
        parallel, across, speed = self.frame(wind)
        terrain, valid = self.terrain_along(parallel, across)
        features = torch.cat((latent, terrain, valid, wind / 10, speed.movedim(-1, 1) / 10), dim=1)
        along, cross = (2 * torch.tanh(self.head(features).float())).unbind(1)
        vector = along.unsqueeze(-1) * parallel + cross.unsqueeze(-1) * across
        return vector.movedim(-1, 1)
