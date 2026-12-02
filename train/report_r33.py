"""Measure the compact model's matched runs by lead time, variable and terrain."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cpu_noche import REF, masks
from modelo import hour


def report(runs, out):
    with np.load(ROOT / "data/train.npz") as train, np.load(ROOT / "data/static.npz") as static:
        times, truth, dem = train["times"].astype(str), train["Y"], static["dem"]
    rows = []
    folders = sorted(folder for root in runs for folder in root.glob("r33_*_s*_f[012]"))
    for folder in folders:
        if not (folder / "DONE").exists():
            continue
        _, mode, seed, split = folder.name.split("_")
        fold = int(split[-1])
        _, val, timestamps, _ = masks(times, fold)
        dates = times[val]
        assert np.array_equal(np.load(folder / "val_times.npy"), dates), folder
        primary = np.load(folder / "val_pred.npy")
        assert primary.shape == truth[val].shape and np.isfinite(primary).all()
        horizon_file = folder / "val_horizons.npy"
        forecast = np.load(horizon_file) if horizon_file.exists() else primary[:, None]
        np.testing.assert_array_equal(forecast[:, 0], primary)
        for lead in range(forecast.shape[1]):
            expected = timestamps[val] + pd.Timedelta(hours=lead)
            wanted = timestamps.get_indexer(expected)
            existing = wanted >= 0
            valid = existing & val[np.maximum(wanted, 0)] & (expected.hour % 3 == 0)
            if fold == 2:
                valid &= dates >= "2024052400"
            take = wanted[valid]
            actual = truth[take]
            for zone, pixels in (("todas", np.ones_like(dem, dtype=bool)), ("<1000m", dem < 1000),
                                 ("1000-3000m", (dem >= 1000) & (dem < 3000)), (">=3000m", dem >= 3000)):
                target = actual[:, pixels]
                prediction = forecast[valid, lead][:, pixels]
                rmse = np.sqrt(np.square(prediction.astype(np.float64) - target).mean((0, 1)))
                persistence = primary[valid][:, pixels]
                persistence_rmse = np.sqrt(np.square(persistence.astype(np.float64) - target).mean((0, 1)))
                rows.append(dict(modelo=mode, semilla=int(seed[1:]), fold=split.upper(), horizonte=lead,
                                 zona=zone, horas=len(take), celdas=int(pixels.sum()),
                                 score=float(1-(rmse/REF).mean()),
                                 **dict(zip(("RH", "T", "U", "V"), rmse)),
                                 delta_vs_persistencia=float(((persistence_rmse-rmse)/REF).mean())))
    if not rows:
        raise ValueError(f"Sin corridas completas en {runs}")
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    print(table[(table.horizonte == 0)&(table.zona.isin(["todas", ">=3000m"]))].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.runs, args.output)
