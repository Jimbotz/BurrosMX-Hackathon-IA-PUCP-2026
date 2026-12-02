"""Compact sequence-to-sequence ConvLSTM downscaling with a separate DEM branch."""
import torch
from torch import nn
from torch.nn import functional as F

from modelo import grid


class ConvLSTMSequence(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.gates = nn.Conv2d(channels + width, 4 * width, 3, padding=1)
        self.norm = nn.GroupNorm(4, width)
        self.width = width

    def forward(self, sequence):
        first = sequence[:, 0, :1]
        memory = torch.zeros_like(first).expand(-1, self.width, -1, -1)
        hidden = memory
        states = []
        for frame in sequence.unbind(1):
            forget, update, output, proposal = self.gates(torch.cat((frame, hidden), 1)).chunk(4, 1)
            memory = forget.sigmoid() * memory + update.sigmoid() * proposal.tanh()
            hidden = output.sigmoid() * memory.tanh()
            states.append(self.norm(hidden))
        return torch.stack(states, dim=1)


class Compact33(nn.Module):
    def __init__(self, static, learned_dem):
        super().__init__()
        self.register_buffer("grid", grid(static), persistent=False)
        dem = torch.as_tensor(static["dem"], dtype=torch.float32)
        self.register_buffer("dem", ((dem - dem.mean()) / dem.std().clamp_min(1e-6))[None, None],
                             persistent=False)
        self.weather = nn.Sequential(ConvLSTMSequence(4, 8), ConvLSTMSequence(8, 8), ConvLSTMSequence(8, 8))
        self.terrain = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.GELU(),
            nn.Conv2d(8, 8, 3, padding=1), nn.GELU(),
            nn.Conv2d(8, 8, 3, padding=1), nn.GELU(),
        ) if learned_dem else nn.Identity()
        self.fusion = nn.Sequential(ConvLSTMSequence(8 + (8 if learned_dem else 1), 16),
                                    ConvLSTMSequence(16, 16))
        self.output = nn.Conv3d(16, 3 * 4, 3, padding=(0, 1, 1))

    def forward(self, coarse):
        batch, steps = coarse.shape[:2]
        features = self.weather(coarse.movedim(-1, 2)).flatten(0, 1)
        fine = F.grid_sample(features, self.grid.expand(len(features), -1, -1, -1).to(features.dtype),
                             align_corners=True)
        dem = self.terrain(self.dem).expand(len(fine), -1, -1, -1)
        sequence = torch.cat((fine, dem.to(fine.dtype)), dim=1).unflatten(0, (batch, steps))
        states = self.fusion(sequence).transpose(1, 2)
        return self.output(states).squeeze(2).unflatten(1, (3, 4)).movedim(2, -1)
