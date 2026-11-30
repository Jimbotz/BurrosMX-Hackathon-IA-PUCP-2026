"""P17B decoders built on the existing R14 model and inference contract."""
import torch
from torch import nn

from modelo_r12 import CNX
from modelo_r14 import Corrida14, build as build_r14


class TaskDecoders(nn.Module):
    def __init__(self, width, kind, original):
        super().__init__()
        groups = {"wide": (4,), "two": (2, 2), "four": (1, 1, 1, 1), "gated": (1, 1, 1, 1)}
        self.original = original
        self.branches = nn.ModuleList()
        for outputs in groups[kind]:
            layers = [CNX(width) for _ in range(2 if kind == "wide" else 1)]
            head = nn.Conv2d(width, outputs, 1)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.branches.append(nn.Sequential(*layers, head))
        if kind == "gated":
            self.experts = nn.ModuleList(CNX(width) for _ in range(3))
            self.gates = nn.ModuleList(nn.Conv2d(width, 3, 1) for _ in range(4))
        else:
            self.experts = None

    def forward(self, features):
        if self.experts is None:
            outputs = [branch(features) for branch in self.branches]
        else:
            experts = torch.stack([expert(features) for expert in self.experts], dim=1)
            outputs = [
                branch((experts * gate(features).softmax(1)[:, :, None]).sum(1))
                for branch, gate in zip(self.branches, self.gates)
            ]
        return self.original(features) + torch.cat(outputs, dim=1)


def build(cfg, st, S):
    model = build_r14(cfg, st, S)
    decoder = cfg.get("p17_decoder", "shared")
    if decoder != "shared":
        model.out = TaskDecoders(model.w, decoder, model.out)
    if cfg.get("p17_method") == "uncertainty":
        model.register_parameter("p17_log_variance", nn.Parameter(torch.zeros(4)))
    return model


class CorridaP17B(Corrida14):
    _build = staticmethod(build)
