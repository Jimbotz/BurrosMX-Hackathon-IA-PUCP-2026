"""
Ensamble adaptativo R8–R10 con el MISMO método de la línea R3–R7 (adaptativo_r4: Gram de errores fuera de muestra,
pesos por variable × hora UTC//3 × banda de altura, regularizados; F2 ajuste, F1 selección, F2+F1 reajuste,
F0 diagnóstico exploratorio). Sirve en una máquina que NO tiene los runs del campeón R6: el grupo "R6aprox" son
los miembros de mayor peso del campeón reentrenados aquí con sus configuraciones exactas (train/ronda7.py --names).

  python train/adaptativo_r8.py                       # compara grupos y escribe r8_final_plan.json
  python train/adaptativo_r8.py --submission train/runs/r8_final_plan.json
"""
import argparse, json
from pathlib import Path

import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits

import adaptativo_r4 as r

R6APROX = ('n_ridge', 'n_ridge_closer', 'n_climwind', 'r6_', 'r8_moe_ctrl')   # r8_moe_ctrl = r6_moe reentrenado aquí


def discover(t):
    names = []
    for p in sorted(r.RUNS.glob('*_f0/DONE')):
        n = p.parent.name[:-3]
        if not n.startswith(('n_', 'r6_', 'r8_', 'r9_', 'r10_', 'r11_', 'r12_', 'r13_')): continue
        if not all((r.RUNS / f'{n}_f{f}' / 'DONE').exists() for f in (0, 1, 2)): continue
        for f in (0, 1, 2): r.load_fold(n, f, t)
        names.append(n)
    return names


def main():
    p = argparse.ArgumentParser(); p.add_argument('--threads', type=int, default=8); p.add_argument('--submission', type=Path); a = p.parse_args()
    with threadpool_limits(limits=a.threads):
        if a.submission: return r.export(a.submission)
        tr = np.load(r.ROOT / 'data/train.npz'); t = tr['times'].astype(str); Y = tr['Y']; z = r.zones(np.load(r.ROOT / 'data/static.npz')['dem'])
        names = discover(t); print('Modelos completos:', len(names), names, flush=True)
        base = [i for i, n in enumerate(names) if n.startswith(R6APROX)]
        r89 = [i for i, n in enumerate(names) if n.startswith(('r8_', 'r9_')) and n != 'r8_moe_ctrl']
        r10 = [i for i, n in enumerate(names) if n.startswith(('r10_', 'r11_', 'r12_', 'r13_'))]   # R10–R13 (destilación, profundidad, compuestas)
        groups = {'R6aprox': base, 'R6aprox_plus_R8R9': base + r89, 'R6aprox_plus_R10aR12': base + r10,
                  'all': base + r89 + r10, 'R8R9R10_only': r89 + r10 + [names.index('r8_moe_ctrl')] if 'r8_moe_ctrl' in names else r89 + r10}
        G = {}
        for f in (2, 1, 0): G[f] = r.gram(names, f, t, Y, z); print('Gram', f, 'OK', flush=True)
        pool = r.pooled(G[1], G[2]); reports, rows, final = [], [], {}
        for group, ids in groups.items():
            if not ids: continue
            prior = np.ones(len(ids)) / len(ids); opts = []
            for mode, lam in [('global', 1.), ('hour', 3.), ('hour_height', 1.), ('hour_height', 3.), ('hour_height', 6.)]:
                w, b = r.fit(G[2], ids, mode, .2, lam, 0., prior); s, _ = r.eval_gram(G[1], ids, w, b)
                q = dict(group=group, mode=mode, local_lam=lam, selection_f1=s, members=len(ids)); opts.append(q); rows.append(q)
            q = max(opts, key=lambda x: x['selection_f1']); w, b = r.fit(pool, ids, q['mode'], .2, q['local_lam'], 0., prior)
            s, rr = r.exact(names, ids, w, b, 0, t, Y, z)
            reports.append(dict(candidate=group, **q, fold0=s, **dict(zip(r.VARS, rr)))); final[group] = r.spec(names, ids, w, b); print(reports[-1], flush=True)
        chosen = max(reports, key=lambda q: q['selection_f1'])['candidate']   # elegido SOLO por F1
        plan = dict(protocol='F2 fit F1 select F2+F1 refit F0 exploratory (adaptativo_r8, sin runs del campeón)', elevation_edges=[1000, 3000],
                    hour_groups='UTC hour // 3', chosen_group=chosen, candidates={'selected': final[chosen], **{k: v for k, v in final.items()}})
        (r.RUNS / 'r8_final_plan.json').write_text(json.dumps(plan, indent=2))
        pd.DataFrame(rows).to_csv(r.RUNS / 'r8_final_candidates.csv', index=False); pd.DataFrame(reports).to_csv(r.RUNS / 'r8_final_report.csv', index=False)
        print(pd.DataFrame(reports).to_string(index=False), flush=True); print('elegido por F1:', chosen, flush=True)


if __name__ == '__main__': main()
