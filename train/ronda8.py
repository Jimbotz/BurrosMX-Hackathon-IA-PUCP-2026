"""
R8 (BurrosMX): cola GPU secuencial y reanudable. Mismos artefactos que R6/R7 (val_pred, val_times, args,
result, DONE; full_* con test_pred, model.pt, stats.npz), así se integran al ensamble adaptativo existente.

  python train/ronda8.py --dry-run
  python -u train/ronda8.py                          # validación forward: folds 2, 1, 0 de cada configuración
  python -u train/ronda8.py --mode full --names r8_moe_oro r8_operator_oro
  python train/ronda8.py --resumen                   # tabla F0/F1/F2/media (métrica fija oficial, horas Kaggle)

Hipótesis de R8 (ver modelo_r8.py): interacción viento GFS × relieve (--oro_r8) y relieve ampliado (--terrain_r8)
sobre las familias con mejor evidencia en R6 (MoE, operador, warping). r8_moe_ctrl = r6_moe exacto en esta GPU,
para medir cuánto cambia el resultado solo por hardware/semilla.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; RUNS = ROOT / 'train' / 'runs'
# BASE de R6 (train/ronda6.py) sin cambios
BASE = ('--base interp --bias_days 14 --lags -3 -2 -1 0 1 2 3 --feats vap daily wind --loss metric --epochs 22 '
        '--swa_from 12 --width 48 --amp --static_plus --init --hour_onehot --lr .0015').split()
CFG = {
    'r8_moe_ctrl':     BASE + ['--arch_r6', 'moe'],
    'r8_moe_oro':      BASE + ['--arch_r6', 'moe', '--oro_r8'],
    'r8_operator_oro': BASE + ['--arch_r6', 'operator', '--rank_r6', '64', '--oro_r8'],
    'r8_warp_oro':     BASE + ['--arch_r6', 'warp', '--oro_r8'],
    'r8_moe_terrain':  BASE + ['--arch_r6', 'moe', '--terrain_r8'],
    'r8_moe_oroterr':  BASE + ['--arch_r6', 'moe', '--oro_r8', '--terrain_r8'],
    'r8_moe_oro_wind': BASE + ['--arch_r6', 'moe', '--oro_r8', '--vw', '.25', '.25', '1.5', '1.5'],
}
FIX = [25.360, 2.0652, 2.6776, 2.0876]


def done(name, full): p = RUNS / name; return (p / 'DONE').is_file() and (p / ('test_pred.npy' if full else 'val_pred.npy')).is_file()


def resumen(CFG=CFG):
    print(f"{'configuración':18s} {'F0':>8s} {'F1':>8s} {'F2':>8s} {'media':>8s}   RMSE F0: RH T U V")
    for n in CFG:
        r = {f: json.loads((RUNS / f'{n}_f{f}' / 'result.json').read_text()) for f in (0, 1, 2) if done(f'{n}_f{f}', False)}
        s = [r[f]['val'] if f in r else None for f in (0, 1, 2)]
        m = sum(x for x in s if x is not None) / max(1, sum(x is not None for x in s))
        v = r[0]['per_var_rmse'] if 0 in r else {}
        print(f'{n:18s} ' + ' '.join(f'{x:8.4f}' if x is not None else '       -' for x in s) + f' {m:8.4f}   '
              + ' '.join(f"{v[k]:.3f}" for k in ('RH', 'T', 'U', 'V') if k in v))


def main(CFG=CFG, script='exp_r8.py'):
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cv', 'full'], default='cv'); p.add_argument('--names', nargs='+')
    p.add_argument('--bs', type=int, default=8); p.add_argument('--threads', type=int, default=4)
    p.add_argument('--dry-run', action='store_true'); p.add_argument('--resumen', action='store_true')
    a = p.parse_args()
    if a.resumen: return resumen(CFG)
    names = a.names or list(CFG); full = a.mode == 'full'
    if set(names) - CFG.keys(): p.error(f'desconocidas: {set(names) - CFG.keys()}')
    if not a.dry_run:
        for f in ('train.npz', 'test.npz', 'static.npz', 'sample_submission.csv'): assert (ROOT / 'data' / f).is_file(), f
        import torch; assert torch.cuda.is_available(), 'CUDA no disponible'
    tareas = [(f'full_{n}' if full else f'{n}_f{f}', n, f) for n in names for f in ([None] if full else [2, 1, 0])]
    t0 = time.time()
    for i, (name, n, f) in enumerate(tareas, 1):
        if done(name, full): print('OMITIDO', name, flush=True); continue
        opts = [o.replace('{fold}', 'full' if full else str(f)) for o in CFG[n]]   # opciones que dependen del fold
        cmd = [sys.executable, '-u', str(ROOT / 'train' / script), '--name', name, '--threads', str(a.threads)] + opts \
            + (['--full'] if full else ['--fold', str(f)]) + ['--device', 'cuda', '--bs', str(a.bs), '--predict_bs', str(a.bs)]
        if a.dry_run: print('INICIO', name, ' '.join(cmd[3:]), flush=True); continue
        out = RUNS / name; out.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy(); env.update({k: str(a.threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')})
        print(f'INICIO {name} ({i}/{len(tareas)}) · {(time.time() - t0) / 60:.0f} min', flush=True)
        with (out / 'console.log').open('a', encoding='utf8') as log:
            log.write('\n' + repr(cmd) + '\n'); log.flush()
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        print('FIN', name, 'OK' if rc == 0 and done(name, full) else f'ERROR {rc}: revisar {out}/console.log', flush=True)
    if not a.dry_run:
        faltan = [x for x, _, _ in tareas if not done(x, full)]
        print('Pendientes:', len(faltan), faltan, flush=True)
        if not full: resumen(CFG)


if __name__ == '__main__': main()
