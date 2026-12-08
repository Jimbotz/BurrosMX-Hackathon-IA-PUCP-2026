"""
Empaqueta para el equipo lo que se entrenó en la PC con la RTX 2060 (R8–R13 y el campeón R6 reproducido).

  python train/empaquetar.py      -> train/runs/BurrosMX_R8_R13_pesos_resultados.zip
                                     train/runs/BurrosMX_R8_R13_predicciones.zip

1) pesos_resultados (ligero): pesos y configuración de cada corrida R8–R13 (folds y full: model.pt, stats.npz,
   args.json, result.json, DONE), pesos del R6 reproducido en `pc2060_repro/` (NO en train/runs: allí se llaman
   igual que los originales r6_* / n_* del compañero y los pisarían), y reportes, planes, pools del maestro y las
   dos submissions candidatas en `pc2060_resultados/`.
2) predicciones (pesado): lo que necesita el ensamble adaptativo para integrar R8–R13 con el pool de 86:
   val_pred/val_times de cada fold, test_pred de cada full y los maestros de destilación (maestro*_f*.npy).
Ambos se descomprimen en la raíz del repo.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; RUNS = ROOT / 'train' / 'runs'
NUEVAS, REPRO = ('r8_', 'r9_', 'r10_', 'r11_', 'r12_', 'r13_'), ('n_ridge', 'n_ridge_closer', 'n_climwind', 'r6_')
LIGEROS, PRED_FOLD, PRED_FULL = ('model.pt', 'stats.npz', 'args.json', 'result.json', 'DONE'), ('val_pred.npy', 'val_times.npy'), ('test_pred.npy',)
RESULTADOS = ['maestro_pool.txt', 'maestro2_pool.txt', 'promedio_r13.out', 'submission_r8_final_plan_selected.csv', 'submission_unet_distill_3semillas.csv'] \
    + [p.name for p in RUNS.glob('r8_final_*')] + [p.name for p in RUNS.glob('adapt_*.out')] + [p.name for p in RUNS.glob('ronda*.out')] + [p.name for p in RUNS.glob('full_r*.out')]

corridas = sorted(d for d in RUNS.iterdir() if d.is_dir() and (d / 'DONE').exists())
nuevas = [d for d in corridas if d.name.removeprefix('full_').startswith(NUEVAS)]
repro = [d for d in corridas if d.name.removeprefix('full_').startswith(REPRO)]


def agregar(z, origen, destino):
    if origen.is_file(): z.write(origen, destino, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1 if origen.suffix == '.npy' else 6); return 1
    return 0


with zipfile.ZipFile(RUNS / 'BurrosMX_R8_R13_pesos_resultados.zip', 'w', allowZip64=True) as z:
    n = sum(agregar(z, d / f, f'train/runs/{d.name}/{f}') for d in nuevas for f in LIGEROS)
    n += sum(agregar(z, d / f, f'pc2060_repro/{d.name}/{f}') for d in repro for f in LIGEROS)
    n += sum(agregar(z, RUNS / f, f'pc2060_resultados/{f}') for f in sorted(set(RESULTADOS)))
    print('pesos_resultados:', n, 'archivos ·', len(nuevas), 'corridas R8–R13 ·', len(repro), 'corridas R6 reproducido', flush=True)

with zipfile.ZipFile(RUNS / 'BurrosMX_R8_R13_predicciones.zip', 'w', allowZip64=True) as z:
    n = sum(agregar(z, d / f, f'train/runs/{d.name}/{f}') for d in nuevas for f in (PRED_FULL if d.name.startswith('full_') else PRED_FOLD) + ('DONE', 'args.json'))
    n += sum(agregar(z, p, f'train/runs/{p.name}') for p in sorted(RUNS.glob('maestro*_f*.npy')))
    print('predicciones:', n, 'archivos', flush=True)

for f in ('BurrosMX_R8_R13_pesos_resultados.zip', 'BurrosMX_R8_R13_predicciones.zip'):
    with zipfile.ZipFile(RUNS / f) as z: assert z.testzip() is None, f
    print(f, f'{(RUNS / f).stat().st_size / 1e6:.0f} MB · verificado')
