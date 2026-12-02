"""Train matched variants of the compact Andean downscaling model."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cpu_noche import REF, fit_base, masks, score
from modelo import hour, windows
from modelo_r33 import Compact33

MODES = {"one": (1, True), "three": (3, True), "direct": (3, False)}


def anchor_indices(timestamps, fit):
    consecutive = np.diff(timestamps.to_numpy()) == np.timedelta64(1, "h")
    complete = fit[2:-2].copy()
    for offset in range(5):
        complete &= fit[offset:offset+len(complete)]
    for offset in range(4):
        complete &= consecutive[offset:offset+len(complete)]
    return np.flatnonzero(complete) + 2


def predict(model, coarse, base, scale, device, size):
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(batch.to(device)).float().cpu() for batch in coarse.split(size)]).numpy()
    p = p * scale + base[:, None]
    p[..., 0] = p[..., 0].clip(0, 100)
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--fold", choices=("0", "1", "2", "full"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    horizon, learned_dem = MODES[args.mode]
    full = args.fold == "full"
    fold = 0 if full else int(args.fold)
    name = f"r33_{args.mode}_s{args.seed}"
    name = f"full_{name}" if full else f"{name}_f{fold}"
    out = ROOT / "train/runs" / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("OMITIDO", name, flush=True)
        return
    cfg = {**vars(args), "fold": fold, "full": full, "name": name, "horizons": horizon,
           "learned_dem": learned_dem, "validation_scope": "forward"}
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = args.device
    amp = dev == "cuda"

    with np.load(ROOT / "data/train.npz") as train, np.load(ROOT / "data/static.npz") as stat:
        x, y, dates = train["X"], train["Y"], train["times"].astype(str)
        static = dict(stat)
    fit, val, timestamps, end = masks(dates, fold, full)
    anchors = anchor_indices(timestamps, fit)
    assert len(anchors) > 0
    base, bias = fit_base(x, y, dates, static, fit, timestamps, end, days=14)
    mu = x[fit].mean((0, 1, 2))
    sd = np.maximum(x[fit].std((0, 1, 2)), 1e-6)
    scale = np.maximum((y[fit] - base[fit]).std((0, 1, 2)), 1e-6)
    stack = torch.from_numpy(windows((x - mu) / sd, dates, [-2, -1, 0]))
    train_x = stack[anchors].to(dev)
    future = anchors[:, None] + np.arange(horizon)
    train_y = torch.from_numpy((y[future] - base[anchors, None]) / scale).to(dev)
    metric_scale = torch.as_tensor(scale / REF, device=dev)
    del future

    model = Compact33(static, learned_dem).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015)
    steps = (len(anchors) + args.bs - 1) // args.bs
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.0015, epochs=args.epochs,
                                                     steps_per_epoch=steps)
    average = torch.optim.swa_utils.AveragedModel(model)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    started = time.monotonic()
    print(name, "ventanas fit", len(anchors), "parámetros", sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(args.epochs):
        model.train()
        for batch in torch.randperm(len(anchors), device=dev).split(args.bs):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                forecast = model(train_x[batch])[:, :horizon]
            error = (forecast.float() - train_y[batch]) * metric_scale
            loss = (error.square().mean((0, 2, 3)) + 1e-8).sqrt().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Pérdida no finita")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            schedule.step()
        if epoch >= args.epochs // 2:
            average.update_parameters(model)
        print(f"ep {epoch+1}/{args.epochs} loss {loss.item():.5f} · {time.monotonic()-started:.0f}s", flush=True)

    net = average.module
    result = dict(name=name, args=cfg, minutes=(time.monotonic()-started)/60,
                  parameters=sum(p.numel() for p in net.parameters()), fit_anchors=len(anchors))
    if full:
        from modelo import grid, interp
        with np.load(ROOT / "data/test.npz") as test:
            x, dates = test["X"], test["times"].astype(str)
        stack = torch.from_numpy(windows((x-mu)/sd, dates, [-2, -1, 0]))
        base = interp(x, grid(static)) + bias[hour(dates)]
        val = np.ones(len(dates), dtype=bool)
    p = predict(net, stack[val], base[val], scale, dev, args.bs)
    assert p.shape[0] == val.sum() and np.isfinite(p).all()
    if full:
        np.save(out / "test_pred.npy", p[:, 0])
    else:
        np.save(out / "val_pred.npy", p[:, 0])
        np.save(out / "val_times.npy", dates[val])
        if horizon > 1:
            np.save(out / "val_horizons.npy", p)
        result.update(score(p[:, 0], y[val], dates[val]))
    torch.save(net.state_dict(), out / "model.pt")
    np.savez(out / "stats.npz", mu_x=mu, sd_x=sd, bias=bias, scale=scale)
    (out / "args.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "DONE").write_text("ok")
    print(result, flush=True)


if __name__ == "__main__":
    main()
