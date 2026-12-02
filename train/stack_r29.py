"""Train a spatial residual model on chronologically cross-fitted forecasts."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modelo_r22 import ScaleHeads

REF = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)
WINDOWS = {
    "F2_tardio": ("2024052300", "2024052400", "2024060100"),
    "F1": ("2024053100", "2024060100", "2024061600"),
    "F0": ("2024061500", "2024061600", "2024070100"),
}
ALPHA = .25


class ResidualModel(nn.Module):
    def __init__(self, channels, thermodynamic=False):
        super().__init__()
        self.thermodynamic = thermodynamic
        self.input = nn.Conv2d(channels, 24, 1)
        self.detail = nn.Sequential(nn.GroupNorm(4, 24), nn.Conv2d(24, 24, 3, padding=1),
                                    nn.GELU(), nn.Conv2d(24, 24, 3, dilation=2, padding=2))
        self.output = ScaleHeads(24, True)
        for layer in (self.output.regional[-1], self.output.detail):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features):
        x = self.input(features)
        output = self.output(x + self.detail(x)).movedim(1, -1)
        if self.thermodynamic:
            humidity = output[..., :1]
            humidity = humidity - humidity.mean((1, 2), keepdim=True)
            output = torch.cat((humidity, output[..., 1:2], torch.zeros_like(output[..., 2:])), dim=-1)
        return output


def features(base, gfs, terrain, times):
    n, h, w, _ = base.shape
    angle = np.array([int(t[-2:]) for t in times], dtype=np.float32) * (np.pi / 12)
    cycle = np.column_stack((np.sin(angle), np.cos(angle)))
    static = np.broadcast_to(terrain[None], (n, h, w, terrain.shape[-1]))
    clock = np.broadcast_to(cycle[:, None, None], (n, h, w, 2))
    return np.concatenate((base, gfs, base - gfs, static, clock), axis=-1).astype(np.float32)


def score(pred, truth):
    error = (pred - truth).astype(np.float64)
    mse = np.square(error).mean(axis=(0, 1, 2))
    return float(1 - (np.sqrt(mse) / REF).mean())


def tensor(x, device):
    return torch.tensor(x, dtype=torch.float32, device=device)


def infer(model, base, gfs, terrain, times, mu, sd, device):
    model.eval()
    x = tensor((features(base, gfs, terrain, times) - mu) / sd, device).movedim(-1, 1)
    with torch.no_grad():
        residual = torch.cat([model(batch) for batch in x.split(16)]).cpu().numpy()
    return residual * REF


def fit(bank, test, fold, seed, out, device, profile):
    times = bank['times'].astype(str)
    output = bank['target']
    terrain = bank['terrain']
    base = bank['anchors']
    gfs = bank['gfs']
    full = fold == 'full'
    thermodynamic = profile != 'original'
    if full:
        keep = np.ones(len(times), dtype=bool)
        limit = (datetime.strptime(times[-1], '%Y%m%d%H') + timedelta(hours=3)).strftime('%Y%m%d%H')
    else:
        limit, lo, hi = WINDOWS[fold]
        keep = times < limit
        check = (times >= lo) & (times < hi)
        assert not np.any(keep & check) and keep.sum() >= 40 and check.sum() >= 40
    if profile == 'recent':
        first = (datetime.strptime(limit, '%Y%m%d%H') - timedelta(days=7)).strftime('%Y%m%d%H')
        keep &= times >= first
        assert keep.sum() >= 40
    x = np.concatenate([features(p[keep], gfs[keep], terrain, times[keep]) for p in base])
    y = np.concatenate([(output[keep] - p[keep]) / REF for p in base])
    mu, sd = x.mean((0, 1, 2), dtype=np.float64).astype(np.float32), x.std((0, 1, 2), dtype=np.float64).astype(np.float32)
    sd = np.maximum(sd, 1e-4)
    s = tensor(np.clip(np.sqrt(np.mean(y ** 2, axis=(0, 1, 2))), .15, 2), device)
    columns = slice(0, 2) if thermodynamic else slice(None)
    s = s[columns]
    x = tensor((x - mu) / sd, device).movedim(-1, 1)
    y = tensor(y, device)
    torch.manual_seed(seed)
    model = ResidualModel(x.shape[1], thermodynamic=thermodynamic).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    average = torch.optim.swa_utils.AveragedModel(model)
    for epoch in range(20):
        model.train()
        total = 0.
        for ids in torch.randperm(len(x), device=device).split(8):
            correction = model(x[ids])[..., columns]
            loss = (((correction - y[ids][..., columns]).square() + .10 * correction.square()) / s).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Pérdida no finita en el corrector')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        if epoch >= 9:
            average.update_parameters(model)
        print(f'{fold} seed={seed} época {epoch+1}/20 pérdida {total/len(x):.6f}', flush=True)
    model = average.module
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / 'model.pt')
    np.savez_compressed(out / 'stats.npz', mu=mu, sd=sd, terrain=terrain)
    args = {'fold': fold, 'seed': seed, 'fit_samples': int(keep.sum()), 'fit_first': times[keep][0],
            'fit_last': times[keep][-1], 'alpha': ALPHA, 'channels': x.shape[1], 'profile': profile}
    (out / 'args.json').write_text(json.dumps(args, indent=2) + '\n')
    if full:
        baseline = test['base']
        delta = infer(model, baseline, test['gfs'], terrain, test['times'].astype(str), mu, sd, device)
        np.save(out / 'test_delta.npy', delta)
        np.save(out / 'test_times.npy', test['times'])
        results = {'delta_sigma': delta.std((0, 1, 2)).tolist()}
    else:
        baseline = base[:, check]
        delta = np.stack([infer(model, p, gfs[check], terrain, times[check], mu, sd, device) for p in baseline])
        truth = output[check]
        after = baseline + ALPHA * delta
        after[..., 0] = after[..., 0].clip(0, 100)
        results = {'baseline': [score(p, truth) for p in baseline], 'new': [score(p, truth) for p in after]}
        np.save(out / 'val_delta.npy', delta)
        np.save(out / 'val_times.npy', times[check])
    (out / 'result.json').write_text(json.dumps(results, indent=2) + '\n')
    (out / 'DONE').write_text('ok')
    print(json.dumps({**args, **results}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--test', type=Path)
    p.add_argument('--fold', choices=[*WINDOWS, 'full'], required=True)
    p.add_argument('--seed', type=int, choices=[0, 1], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--profile', choices=['original', 'thermo', 'recent'], default='original')
    args = p.parse_args()
    if args.fold == 'full' and args.test is None:
        p.error('--full necesita --test')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.backends.cudnn.allow_tf32 = True
    with np.load(args.bank, allow_pickle=False) as bank:
        if args.test:
            with np.load(args.test, allow_pickle=False) as test:
                fit(bank, test, args.fold, args.seed, args.out, args.device, args.profile)
        else:
            fit(bank, None, args.fold, args.seed, args.out, args.device, args.profile)


if __name__ == '__main__':
    main()
