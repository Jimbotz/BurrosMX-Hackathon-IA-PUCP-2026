"""Coarse GFS attention with a matched local neighborhood control."""
import torch
from torch import nn


class WeatherContext(nn.Module):
    def __init__(self, channels, global_context):
        super().__init__()
        coordinates = torch.cartesian_prod(torch.arange(17), torch.arange(13))
        normalized = 2.0 * coordinates / torch.tensor([16., 12.]) - 1.0
        self.register_buffer("coordinates", normalized, persistent=False)
        distance = (coordinates[:, None] - coordinates[None]).abs().amax(dim=-1)
        self.register_buffer("mask", None if global_context else distance > 2, persistent=False)
        self.position = nn.Linear(2, channels)
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 2 * channels),
                                 nn.GELU(), nn.Linear(2 * channels, channels))
        self.attention_scale = nn.Parameter(torch.tensor(.10))
        self.mlp_scale = nn.Parameter(torch.tensor(.10))

    def forward(self, features):
        tokens = features.flatten(2).transpose(1, 2)
        query = self.norm(tokens + self.position(self.coordinates).to(tokens.dtype))
        context, _ = self.attention(query, query, query, attn_mask=self.mask, need_weights=False)
        residual = tokens + self.attention_scale * context
        residual = residual + self.mlp_scale * self.mlp(residual)
        return residual.transpose(1, 2).reshape_as(features)
