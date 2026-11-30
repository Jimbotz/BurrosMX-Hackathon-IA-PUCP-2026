"""Regression checks for projected gradients and compatible decoder outputs."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modelo_p17b import TaskDecoders
from p17b_objectives import TaskOptimization, project


def main():
    torch.set_num_threads(1)
    positive = torch.tensor([[1., 1.], [2., 1.], [0., 1.], [1., 2.]])
    assert torch.equal(project(positive, 0), positive)
    opposed = torch.tensor([[1., 0.], [-1., 0.], [0., 0.], [0., 1.]])
    assert torch.equal(project(opposed, 0)[:3], torch.zeros((3, 2)))
    assert torch.equal(project(opposed, 1), project(opposed, 1))

    torch.manual_seed(1)
    features = torch.rand(2, 8, 10, 5)
    original = nn.Conv2d(8, 4, 1)
    for kind in ("wide", "two", "four", "gated"):
        model = TaskDecoders(8, kind, original)
        actual = model(features)
        assert torch.equal(actual, original(features))
        actual.square().mean().backward()
        assert all(branch[-1].weight.grad.abs().sum().item() > 0 for branch in model.branches)

    model = nn.Module()
    model.enc = nn.Linear(1, 1, bias=False)
    model.cond = nn.Identity()
    model.stem = nn.Identity()
    model.blocks = nn.Identity()
    output = model.enc(torch.ones(1, 1)).squeeze()
    tasks = output * torch.tensor([2., -1., 1., -1.])
    optimization = TaskOptimization(model, "pcgrad", "cpu")
    optimization.step(tasks, output * 3, torch.amp.GradScaler("cuda", enabled=False), 0, 7, True)
    np.testing.assert_allclose(model.enc.weight.grad.numpy(), [[3.]], atol=1e-6)
    assert {x["conflict_fraction"] for x in optimization.rows()} == {0.0, 1.0}
    print("P17B OK: projection, common gradient, diagnostics and decoders")


if __name__ == "__main__":
    main()
