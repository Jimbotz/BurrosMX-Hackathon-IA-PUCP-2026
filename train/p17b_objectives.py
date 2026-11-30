"""Per-task losses and optimization of shared weather-model parameters."""
import random
from itertools import combinations

import torch


TASKS = ("RH", "T", "U", "V")
PAIRS = tuple(combinations(range(4), 2))


def project(gradients, seed):
    """Project against the original task gradients in a reproducible random order."""
    gram = gradients @ gradients.T
    eye = torch.eye(len(gradients), device=gradients.device)
    weights = eye.clone()
    rng = random.Random(seed)
    for task in range(len(gradients)):
        others = [i for i in range(len(gradients)) if i != task]
        rng.shuffle(others)
        for other in others:
            dot = weights[task] @ gram[:, other]
            weights[task, other] -= dot.clamp(max=0) / gram[other, other].clamp(min=1e-24)
    return weights @ gradients


class TaskOptimization:
    def __init__(self, model, method, device):
        self.method = method
        modules = (model.enc, model.cond, model.stem, model.blocks)
        self.shared = tuple(p for module in modules for p in module.parameters() if p.requires_grad)
        self.gradnorm = tuple(p for p in model.blocks.parameters() if p.requires_grad)
        self.weight = torch.ones(4, device=device)
        self.initial = None
        self.log_variance = getattr(model, "p17_log_variance", None)
        self.observations = []

    def state_dict(self):
        return {"weight": self.weight, "initial": self.initial}

    def load_state_dict(self, state):
        self.weight.copy_(state["weight"])
        self.initial = None if state["initial"] is None else state["initial"].to(self.weight.device)

    def step(self, tasks, common, scaler, batch, seed, diagnose):
        method = self.method
        scalar = tasks.mean() + common
        collect = diagnose or method in {"pcgrad", "gradnorm"}
        if collect:
            params = self.shared if diagnose or method == "pcgrad" else self.gradnorm
            scale = scaler.get_scale()
            grads = []
            for task in tasks.unbind():
                pieces = torch.autograd.grad(
                    scaler.scale(task), params, retain_graph=True, allow_unused=True,
                )
                grads.append(torch.cat([
                    (grad.detach() / scale if grad is not None else torch.zeros_like(param)).flatten()
                    for param, grad in zip(params, pieces)
                ]))
            gradients = torch.stack(grads)
            finite = torch.isfinite(gradients).all().item()
            if diagnose and finite:
                gram = gradients @ gradients.T
                norms = gram.diagonal().clamp(min=0).sqrt()
                self.observations.append((gram.detach().cpu(), norms.detach().cpu()))
            if method == "gradnorm" and finite:
                block_size = sum(p.numel() for p in self.gradnorm)
                norms = gradients[:, -block_size:].norm(dim=1)
                norms = norms / norms.mean().clamp(min=1e-12)
                if self.initial is None:
                    self.initial = tasks.detach().clamp(min=1e-8)
                relative = tasks.detach() / self.initial
                relative = relative / relative.mean().clamp(min=1e-12)
                current = self.weight * norms
                target = current.mean() * relative.sqrt()
                self.weight = (self.weight - .025 * (current - target).sign() * norms).clamp(min=.05)
                self.weight = self.weight / self.weight.mean()
        if method == "gradnorm":
            scalar = (tasks * self.weight).mean() + common
        elif method == "uncertainty":
            noise = self.log_variance.clamp(-4, 4)
            scalar = (torch.exp(-noise) * tasks + .5 * noise).mean() + common
        elif method == "alternating":
            scalar = tasks[(batch + seed) % len(TASKS)] + common
        scaler.scale(scalar).backward()
        if method == "pcgrad" and finite:
            correction = (project(gradients, seed + 1000003 * batch) - gradients).mean(0)
            chunks = correction.split([p.numel() for p in params])
            for param, chunk in zip(params, chunks):
                if param.grad is not None:
                    param.grad.add_(chunk.reshape_as(param), alpha=scale)

    def rows(self):
        if not self.observations:
            return []
        grams, norms = (torch.stack(items) for items in zip(*self.observations))
        self.observations.clear()
        rows = []
        for left, right in PAIRS:
            dot = grams[:, left, right]
            cosine = dot / (norms[:, left] * norms[:, right]).clamp(min=1e-12)
            rows.append({
                "pair": f"{TASKS[left]}-{TASKS[right]}",
                "cosine": float(cosine.mean()),
                "conflict_fraction": float((dot < 0).float().mean()),
                "left_norm": float(norms[:, left].mean()),
                "right_norm": float(norms[:, right].mean()),
                "samples": len(dot),
            })
        return rows
