"""Compare fixed mixtures against reproducible historical validation baselines."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import adaptativo_r4 as legacy
import adaptativo_r14 as r14
import adaptativo_r15 as r15
from ronda15 import META as R15_META

ARCHIVE = re.compile(r"r(?:8|9|10|11|12|13)_.+")
REPLAY = re.compile(r"repro_(?:r6_|n_).+")
CANDIDATE = re.compile(r"(?:r14_|r15_|p17b_).+")
SSL = ("r15_warp_ssl_s0", "r15_warp_ssl_s1")
WARP_PCGRAD = tuple(f"p17b_{method}_warp_s{seed}" for method in ("control", "pcgrad") for seed in (0, 1))
MASKS = {
    "todo": [1, 1, 1, 1], "termodinamica": [1, 1, 0, 0], "viento": [0, 0, 1, 1],
    "RH": [1, 0, 0, 0], "T": [0, 1, 0, 0], "U": [0, 0, 1, 0], "V": [0, 0, 0, 1],
}
STRENGTHS = (.05, .10, .20)


def score(sse, cells):
    if not cells:
        return float("nan")
    return float(1 - (np.sqrt(np.maximum(sse, 0) / cells) / r14.REF).mean())


def products(base, candidate):
    base, candidate = base.astype(np.float64), candidate.astype(np.float64)
    return np.array([(base * base).sum((0, 1, 2)), (base * candidate).sum((0, 1, 2)),
                     (candidate * candidate).sum((0, 1, 2))])


def blend_sse(stats, amount):
    return (1 - amount) ** 2 * stats[0] + 2 * amount * (1 - amount) * stats[1] + amount ** 2 * stats[2]


def covers_wind_only(name):
    return (R15_META.get(name, {}).get("mask") == "wind"
            or name.startswith(("r14_local_", "r14_linear_")))


def seedless(name):
    return re.sub(r"_s[0-9]+$", "", name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    r14.RUNS = args.runs.resolve()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with np.load(r14.ROOT / "data/train.npz") as src:
        times, X, Y = src["times"].astype(str), src["X"], src["Y"]
    with np.load(r14.ROOT / "data/static.npz") as src:
        elevation = np.digitize(src["dem"], [1000, 3000])
    fit, _, _, _ = r14.masks(times, 2)
    scored = r14.hour(times) % 3 == 0
    q = float(np.quantile(np.linalg.norm(r14.wind(X[fit & scored]), axis=1), 2/3))
    regimes = r14.regimes(X, q)
    names_by_fold = {f: {} for f in (0, 1, 2)}
    exclusions = {}
    for folder in sorted(r14.RUNS.glob("*_f[012]/DONE")):
        name, fold = folder.parent.name.rsplit("_f", 1)
        if not (ARCHIVE.fullmatch(name) or REPLAY.fullmatch(name) or CANDIDATE.fullmatch(name)):
            continue
        f = int(fold)
        # Defer reading F0 predictions until the selection file has been written.
        try:
            if f != 0:
                r14.pred(name, f, times)
            elif not all((folder.parent / k).is_file() for k in ("args.json", "val_pred.npy", "val_times.npy")):
                raise ValueError("artefactos incompletos")
        except (AssertionError, OSError, ValueError) as exc:
            exclusions[folder.parent.name] = str(exc)
            continue
        names_by_fold[f][name] = folder.parent

    common = set.intersection(*(set(v) for v in names_by_fold.values()))
    members = sorted(n for n in common if ARCHIVE.fullmatch(n) and n != "r8_moe_ctrl")
    if len(members) != 35:
        raise ValueError(f"Inventario histórico esperado 35; encontrado {len(members)}. {exclusions}")
    original_r13, r13_w, r13_b = r14.loadplan(r14.R13PLAN, repro=True)
    replayed = [n.replace("repro:", "repro_") for n in original_r13]
    pools = {"Historico_R8_R13": members}
    if set(replayed) <= common:
        pools["R13_reconstruido"] = replayed
    anchor = next(reversed(pools))
    refs = {label: (label, False) for label in pools}
    if set(SSL) <= common:
        refs[anchor + "_mas_Warp_SSL"] = (anchor, True)
    provenance = {
        "archived_members": pools, "exclusions": exclusions, "references": list(refs),
        "reference_scope": "R13 validado contra su registro. Faltan las salidas agregadas de R14/R15 y los 86 originales de R6.",
        "folds": {"F2_early_fit": "16–22 mayo", "gap": "23 mayo", "F2_late_eval": "24–31 mayo",
                  "F1_fit": "F2 completo", "F0_fit": "F2 + F1 después del cierre de la selección"},
        "threshold": q,
    }
    (out / "inventory.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    print("Miembros históricos", len(members), "referencias", refs, flush=True)
    plans = {}
    with threadpool_limits(limits=args.threads):
        for pool, models in pools.items():
            early = r15.gram(models, 2, times, Y, regimes, elevation, "early")
            f2 = r15.gram(models, 2, times, Y, regimes, elevation)
            prior = np.full(len(models), 1 / len(models))
            ids = list(range(len(models)))
            if pool == "R13_reconstruido":
                config = {}
                for fold, data in ((2, early), (1, f2)):
                    w, b = legacy.fit(tuple(x.sum(0) for x in data), ids, "hour_height", .2, 1., 0., prior)
                    config[fold] = (np.broadcast_to(w, (4, *w.shape)), np.broadcast_to(b, (4, *b.shape)))
                config[0] = (np.broadcast_to(r13_w, (4, *r13_w.shape)), np.broadcast_to(r13_b, (4, *r13_b.shape)))
                plans[pool] = config
            else:
                f1 = r15.gram(models, 1, times, Y, regimes, elevation)
                plans[pool] = {f: r14.fit(data, ids, "hour_height", prior)
                               for f, data in [(2, early), (1, f2), (0, r15.plus(f2, f1))]}

    def fold_data(f, use_late=True):
        _, val, _, _ = r14.masks(times, f)
        tt = times[val]
        keep = scored[val] & ((tt >= "2024052400") if f == 2 and use_late else True)
        return tt, keep, regimes[val], Y[val]

    def prediction(ns, f, keep):
        return np.mean([r14.pred(n, f, times)[keep] for n in ns], axis=0, dtype=np.float32)

    def base_error(f, label):
        tt, keep, reg, target = fold_data(f)
        pool, add_ssl = refs[label]
        w, b = plans[pool][f]
        archived = r14.combine([r14.pred(n, f, times)[keep] for n in pools[pool]], tt[keep],
                               reg[keep], elevation, w, b)
        if add_ssl:
            archived = .8 * archived + .2 * prediction(SSL, f, keep)
        return archived - target[keep], (reg[keep] == 3)

    names = sorted(n for n in names_by_fold[1] if CANDIDATE.fullmatch(n))
    groups = {n: (n,) for n in names}
    for name in names:
        family = seedless(name)
        friends = tuple(n for n in names if seedless(n) == family)
        if len(friends) >= 2:
            groups[family + "_promedio"] = friends
    if set(WARP_PCGRAD) <= set(names):
        groups["p17b_warp_control_y_pcgrad_50_50"] = WARP_PCGRAD

    reference_rows, rows, selections = [], [], {}
    for label in refs:
        e1, like = base_error(1, label)
        e2, _ = base_error(2, label)
        n1, n2, nlike = (len(x) * 2450 for x in (e1, e2, e1[like]))
        sse1 = np.square(e1, dtype=np.float64).sum((0, 1, 2))
        sse2 = np.square(e2, dtype=np.float64).sum((0, 1, 2))
        s1 = score(sse1, n1)
        s2 = score(sse2, n2)
        sl = score(np.square(e1[like], dtype=np.float64).sum((0, 1, 2)), nlike)
        reference = {"reference": label, "F1": s1, "F2_tardio": s2, "F1_like": sl}
        reference.update(zip((f"F1_{v}" for v in r14.VARS), np.sqrt(sse1 / n1)))
        reference.update(zip((f"F2_tardio_{v}" for v in r14.VARS), np.sqrt(sse2 / n2)))
        reference_rows.append(reference)
        by_reference = []
        _, keep1, _, y1 = fold_data(1)
        _, keep2, _, y2 = fold_data(2)
        for name, ns in groups.items():
            matched2 = set(ns) <= set(names_by_fold[2])
            has_f0 = set(ns) <= set(names_by_fold[0])
            c1 = prediction(ns, 1, keep1) - y1[keep1]
            m1, ml = products(e1, c1), products(e1[like], c1[like])
            m2 = products(e2, prediction(ns, 2, keep2) - y2[keep2]) if matched2 else None
            for mask, channels in MASKS.items():
                if any(covers_wind_only(n) for n in ns) and any(channels[:2]):
                    continue
                for weight in STRENGTHS:
                    amount = np.array(channels) * weight
                    f1_score = score(blend_sse(m1, amount), n1)
                    f2_score = score(blend_sse(m2, amount), n2) if matched2 else float("nan")
                    ls = score(blend_sse(ml, amount), nlike)
                    row = dict(reference=label, candidate=name, mask=mask, weight=weight, members=len(ns),
                               F1=f1_score, delta_F1=f1_score-s1, F2_tardio=f2_score,
                               delta_F2_tardio=f2_score-s2, delta_F1_like=ls-sl)
                    row["eligible"] = bool(matched2 and has_f0 and row["delta_F1"] >= .0002
                                           and row["delta_F2_tardio"] > 0 and row["delta_F1_like"] >= -.0003)
                    by_reference.append(row)
        rows.extend(by_reference)
        eligible = [r for r in by_reference if r["eligible"]]
        if eligible:
            selected = max(eligible, key=lambda r: r["delta_F1"])
            selections[label] = dict(selected, members_names=groups[selected["candidate"]])
        else:
            selections[label] = None
        print(label, "F1", round(s1, 6), "F2 tardío", round(s2, 6), "candidatos", len(by_reference),
              "elegibles", len(eligible), flush=True)

    ranked = pd.DataFrame(rows).sort_values(["reference", "eligible", "delta_F1"], ascending=[True, False, False])
    ranked.to_csv(out / "mezclas.csv", index=False)
    (out / "selection.json").write_text(json.dumps(selections, indent=2, ensure_ascii=False))
    diagnostics = []
    _, keep0, _, y0 = fold_data(0)
    for row in reference_rows:
        label = row["reference"]
        base, _ = base_error(0, label)
        cells = len(base) * 2450
        sse0 = np.square(base, dtype=np.float64).sum((0, 1, 2))
        row["F0"] = score(sse0, cells)
        row.update(zip((f"F0_{v}" for v in r14.VARS), np.sqrt(sse0 / cells)))
        selected = selections[label]
        stats = {}
        for trial in rows:
            if trial["reference"] != label or not trial["eligible"]:
                continue
            name = trial["candidate"]
            if name not in stats:
                stats[name] = products(base, prediction(groups[name], 0, keep0) - y0[keep0])
            amount = trial["weight"] * np.array(MASKS[trial["mask"]])
            s0 = score(blend_sse(stats[name], amount), cells)
            diag = dict(trial, F0=s0, delta_F0=s0 - row["F0"])
            diagnostics.append(diag)
            if selected and all(trial[k] == selected[k] for k in ("candidate", "mask", "weight")):
                selected.update(F0=s0, delta_F0=diag["delta_F0"])
    pd.DataFrame(diagnostics, columns=[*ranked.columns, "F0", "delta_F0"]).to_csv(
        out / "f0_elegibles.csv", index=False,
    )
    reference_table = pd.DataFrame(reference_rows)
    if "R13_reconstruido" in refs:
        original = reference_table.set_index("reference").loc["R13_reconstruido"]
        plan = json.loads(r14.R13PLAN.read_text())
        recorded = pd.read_csv(r14.R13PLAN.with_name("r8_final_report.csv")).set_index("candidate")
        expected = recorded.loc[plan["chosen_group"]]
        if abs(original["F1"] - expected["selection_f1"]) > .0001 or abs(original["F0"] - expected["fold0"]) > .0001:
            raise ValueError(f"La referencia R13 difiere del registro: {original.to_dict()}")
    reference_table.to_csv(out / "referencias.csv", index=False)
    (out / "diagnostico.json").write_text(json.dumps(selections, indent=2, ensure_ascii=False))

    standalone = []
    for f in (0, 1, 2):
        _, keep, _, y = fold_data(f, use_late=False)
        for name, ns in groups.items():
            if not set(ns) <= set(names_by_fold[f]):
                continue
            e = prediction(ns, f, keep) - y[keep]
            rmse = np.sqrt(np.square(e, dtype=np.float64).mean((0, 1, 2)))
            standalone.append(dict(name=name, fold=f, members=len(ns),
                                   score=float(1-(rmse/r14.REF).mean()) if not any(covers_wind_only(n) for n in ns)
                                   else float("nan"),
                                   wind=float(1-(rmse[2:]/r14.REF[2:]).mean()), **dict(zip(r14.VARS, rmse))))
    individual = pd.DataFrame(standalone)
    individual.to_csv(out / "individuales.csv", index=False)
    direct = []
    for row in standalone:
        name, f = row["name"], row["fold"]
        control = R15_META.get(name, {}).get("control")
        if name.startswith("r14_"):
            if "_matrix_s" in name or "_rotation_s" in name:
                control = name.replace("_matrix_s", "_addctrl_s").replace("_rotation_s", "_addctrl_s")
            elif name == "r14_warp_windteacher":
                control = "r14_warp_addctrl_s0"
            elif name == "r14_moe_matrix_distill":
                control = "r12_moe_unet_distill"
            elif "_unet_distill_" in name:
                control = name.replace("_unet_distill_", "_a3_")
        if not control or control not in names_by_fold[f]:
            continue
        _, keep, _, y = fold_data(f, use_late=False)
        error = prediction((control,), f, keep) - y[keep]
        rmse = np.sqrt(np.square(error, dtype=np.float64).mean((0, 1, 2)))
        wind_only = covers_wind_only(name)
        base = float(1 - (rmse[2:] / r14.REF[2:]).mean()) if wind_only else float(1 - (rmse / r14.REF).mean())
        value = row["wind"] if wind_only else row["score"]
        direct.append(dict(variant=name, control=control, fold=f, metric="viento" if wind_only else "global",
                           score=value, control_score=base, delta=value - base))
    pd.DataFrame(direct, columns=["variant", "control", "fold", "metric", "score", "control_score", "delta"]).to_csv(
        out / "controles_emparejados.csv", index=False,
    )
    print(json.dumps(selections, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
