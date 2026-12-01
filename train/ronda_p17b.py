"""Reproducible, resumable P17B experiment queue and metric export."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from ronda8 import BASE, ROOT, RUNS


FAMILIES = ("moe", "warp")
PRIMARY = ("control", "pcgrad", "two")
EXTRA = ("wide", "four", "gated", "gradnorm", "uncertainty", "alternating", "pcgrad_two", "distill", "pcgrad_distill")
VARIANTS = {
    "control": ("control", "shared"),
    "pcgrad": ("pcgrad", "shared"),
    "wide": ("control", "wide"),
    "two": ("control", "two"),
    "four": ("control", "four"),
    "gated": ("control", "gated"),
    "gradnorm": ("gradnorm", "shared"),
    "uncertainty": ("uncertainty", "shared"),
    "alternating": ("alternating", "shared"),
    "pcgrad_two": ("pcgrad", "two"),
    "distill": ("control", "shared"),
    "pcgrad_distill": ("pcgrad", "shared"),
}
CONTROLS = {"two": "wide", "pcgrad_two": "two", "pcgrad_distill": "distill"}
ARTIFACTS = ("DONE", "val_pred.npy", "val_times.npy", "result.json", "args.json", "model.pt", "stats.npz")
TASKS = ("RH", "T", "U", "V")


def job_name(family, variant, seed, fold):
    return f"p17b_{variant}_{family}_s{seed}_f{fold}"


def complete(folder):
    return all((folder / name).is_file() for name in ARTIFACTS)


def teacher(fold, device):
    from cpu_noche import masks
    from modelo_p17b import CorridaP17B

    out = RUNS / f"p17b_teacher_f{fold}.npy"
    if out.exists():
        return
    with np.load(ROOT / "data/train.npz") as data:
        X, times = data["X"], data["times"].astype(str)
    train, _, _, _ = masks(times, fold)
    predictions = []
    for family in FAMILIES:
        folder = RUNS / job_name(family, "control", 0, fold)
        if not complete(folder):
            raise RuntimeError(f"Falta el control para el maestro {folder.name}")
        model = CorridaP17B(folder, dev=device)
        predictions.append(model.predecir(X[train], times[train]))
    targets = np.full((len(X), 70, 35, 4), np.nan, dtype=np.float32)
    targets[train] = np.mean(predictions, axis=0)
    if not np.isfinite(targets[train]).all():
        raise ValueError("Maestro no finito")
    temp = out.with_suffix(".tmp.npy")
    np.save(temp, targets)
    temp.replace(out)


def run(job, args, deadline):
    family, variant, seed, fold = job
    name = job_name(*job)
    folder = RUNS / name
    if complete(folder):
        return
    if deadline <= time.monotonic():
        raise TimeoutError("Se agotó el presupuesto de tiempo")
    method, decoder = VARIANTS[variant]
    opts = BASE.copy()
    if args.epochs:
        opts[opts.index("--epochs") + 1] = str(args.epochs)
        opts[opts.index("--swa_from") + 1] = str(max(1, 1 + args.epochs // 2))
    if variant in {"distill", "pcgrad_distill"}:
        teacher(fold, args.device)
        opts += ["--distill_r10", f"train/runs/p17b_teacher_f{fold}.npy", "--distill_alpha", ".5"]
    if family == "operator":
        opts += ["--rank_r6", "64"]
    if family == "unet":
        family, opts = "warp", opts + ["--deep_r12", "unet"]
    folder.mkdir(parents=True, exist_ok=True)
    print("INICIO", name, flush=True)
    cmd = [
        sys.executable, "-u", "train/exp_r16.py", *opts, "--name", name,
        "--arch_r6", family, "--seed", str(seed), "--fold", str(fold),
        "--p17-method", method, "--p17-decoder", decoder, "--device", args.device,
        "--threads", str(args.threads), "--bs", str(args.batch), "--predict_bs", str(args.batch),
    ]
    with (folder / "console.log").open("a") as log:
        try:
            child = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=max(1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Tiempo agotado durante {name}, checkpoint conservado") from exc
    if child.returncode or not complete(folder):
        failure = dict(name=name, returncode=child.returncode, args=cmd[2:])
        (folder / "failure.json").write_text(json.dumps(failure, indent=2))
        print("FALLO", name, child.returncode, flush=True)
        return
    (folder / "failure.json").unlink(missing_ok=True)
    print("FIN", name, (folder / "result.json").read_text(), flush=True)


def report():
    from adaptativo_r14 import REF, hour, masks, pred, regimes, wind

    folders = sorted(p for p in RUNS.glob("p17b_*_f[0-2]") if complete(p))
    if not folders:
        return pd.DataFrame(), pd.DataFrame()
    with np.load(ROOT / "data/train.npz") as data:
        times, X, Y = data["times"].astype(str), data["X"], data["Y"]
    fit, _, _, _ = masks(times, 2)
    scored = hour(times) % 3 == 0
    q = float(np.quantile(np.linalg.norm(wind(X[fit & scored]), axis=1), 2/3))
    regime = regimes(X, q)
    rows, gradients, mixes = [], [], []
    fold_masks = {f: masks(times, f)[1] for f in range(3)}

    def metrics(error, sub):
        if not sub.any():
            return float("nan"), np.full(4, np.nan)
        rmse = np.sqrt(np.mean(np.square(error[sub]), axis=(0, 1, 2), dtype=np.float64))
        return float(1 - (rmse / REF).mean()), rmse

    for folder in folders:
        result = json.loads((folder / "result.json").read_text())
        prefix, family, seed, fold = folder.name.rsplit("_", 3)
        variant = prefix.removeprefix("p17b_")
        fit = fold_masks[int(fold[1:])]
        error = pred(folder.name.rsplit("_", 1)[0], int(fold[1:]), times) - Y[fit]
        mask = scored[fit]
        rg = regime[fit]
        score, rmse = metrics(error, mask)
        like = mask & (rg == 3)
        like_score, like_rmse = metrics(error, like)
        control_name = job_name(family, CONTROLS.get(variant, "control"), int(seed[1:]), int(fold[1:]))
        row = dict(name=folder.name, family=family, variant=variant, seed=int(seed[1:]), fold=int(fold[1:]),
                   control=control_name, score=score, wind_score=1 - (rmse[2:] / REF[2:]).mean(),
                   score_like=like_score, wind_like=1 - (like_rmse[2:] / REF[2:]).mean(),
                   hours=int(mask.sum()), hours_like=int(like.sum()), regime_threshold=q,
                   strong_score=metrics(error, mask & (rg >= 2))[0],
                   east_score=metrics(error, mask & (rg % 2 == 1))[0],
                   strong_hours=int((mask & (rg >= 2)).sum()), east_hours=int((mask & (rg % 2 == 1)).sum()),
                   minutes=result["minutes"], epochs=result["epochs"], parameters=result["parameters"],
                   hardware=result["hardware"], peak_vram_mib=result["peak_vram_mib"], **dict(zip(TASKS, rmse)))
        rows.append(row)
        if variant in {"two", "four"}:
            base_name = job_name(family, "control", row["seed"], row["fold"])
            control_name = row["control"] if complete(RUNS / row["control"]) else base_name
        if folder.name != control_name and complete(RUNS / control_name):
            partner = pred(control_name.rsplit("_", 1)[0], row["fold"], times) - Y[fit]
            base_score, _ = metrics(partner, mask)
            for alpha in (.2, .5):
                blended, blended_rmse = metrics((1 - alpha) * partner + alpha * error, mask)
                mixes.append(dict(name=folder.name, control=control_name, fold=row["fold"], alpha=alpha,
                                  score=blended, delta=blended - base_score,
                                  wind_score=1 - (blended_rmse[2:] / REF[2:]).mean()))
        for diagnostic in folder.glob("grad_ep*.json"):
            for observation in json.loads(diagnostic.read_text()):
                gradients.append(dict(model=folder.name, fold=row["fold"], seed=row["seed"],
                                      epoch=int(diagnostic.stem.removeprefix("grad_ep")), **observation))
    individual = pd.DataFrame(rows)
    paired = individual.merge(individual[["name", "score", "wind_score", *TASKS]], left_on="control",
                              right_on="name", suffixes=("", "_control"))
    paired = paired[paired.name != paired.control].copy()
    for field in ("score", "wind_score", *TASKS):
        paired[f"delta_{field}"] = paired[field] - paired[f"{field}_control"]
    output = RUNS / "p17b_reports"
    output.mkdir(exist_ok=True)
    individual.to_csv(output / "individual.csv", index=False)
    paired.to_csv(output / "paired.csv", index=False)
    pd.DataFrame(gradients).to_csv(output / "gradient_diagnostics.csv", index=False)
    pd.DataFrame(mixes).to_csv(output / "ensemble_candidates.csv", index=False)
    return individual, paired


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot", "study", "followup", "report"])
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--hours", type=float, default=12)
    p.add_argument("--epochs", type=int)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.stage == "report":
        report()
        return

    deadline = time.monotonic() + args.hours * 3600
    pilot = [(family, variant, 0, 1) for family in FAMILIES for variant in ("control", "pcgrad")]
    broad = ([(family, "wide", seed, f) for f in (1, 2) for family in FAMILIES for seed in (0, 1)]
             + [(family, variant, 0, 1) for variant in EXTRA if variant != "wide" for family in FAMILIES]
             + [(family, variant, 0, 1) for family in ("operator", "unet") for variant in ("control", "pcgrad")])
    core = [(family, variant, seed, f) for f in (1, 2) for seed in (0, 1)
            for family in FAMILIES for variant in PRIMARY]
    followup = (("moe", "distill"), ("warp", "uncertainty"))
    if args.stage == "pilot":
        jobs = pilot
    elif args.stage == "followup":
        jobs = [(family, variant, seed, fold) for family, variant in followup
                for seed, fold in ((1, 1), (0, 2), (1, 2))]
    else:
        jobs = list(dict.fromkeys(pilot + broad + core))
    if args.dry_run:
        for job in jobs:
            print(job_name(*job))
        return
    try:
        for index, job in enumerate(jobs):
            run(job, args, deadline)
            if index == len(pilot) - 1 or (index + 1) % 8 == 0:
                report()
        if args.stage == "study":
            _, paired = report()
            oracle = RUNS / "p17b_reports" / "selection.json"
            if not oracle.exists() and not paired.empty:
                primary = paired[(paired.fold == 1) & paired.variant.isin(PRIMARY[1:])]
                winners = primary.groupby(["family", "variant"]).agg(
                    delta=("delta_score", "mean"), seeds=("seed", "nunique"),
                ).reset_index()
                winners = winners[winners.seeds == 2].sort_values("delta", ascending=False)
                oracle.write_text(winners.to_json(orient="records", indent=2))
            if oracle.exists():
                for family in FAMILIES:
                    for seed in (0, 1):
                        for variant in (*PRIMARY, "wide"):
                            run((family, variant, seed, 0), args, deadline)
        if args.stage == "followup":
            _, paired = report()
            checks = []
            for family, variant in followup:
                match = paired[(paired.family == family) & (paired.variant == variant)]
                f1, f2 = (match[match.fold == f].delta_score for f in (1, 2))
                checks.append({"family": family, "variant": variant, "f1_deltas": f1.tolist(),
                               "f2_deltas": f2.tolist(), "eligible": len(f1) == len(f2) == 2
                               and bool((f1 > 0).all() and f2.mean() > 0)})
            (RUNS / "p17b_reports" / "followup_selection.json").write_text(json.dumps(checks, indent=2))
            for family, variant in followup:
                for seed in (0, 1):
                    run((family, variant, seed, 0), args, deadline)
    except TimeoutError as exc:
        print(exc, flush=True)
    finally:
        report()


if __name__ == "__main__":
    main()
