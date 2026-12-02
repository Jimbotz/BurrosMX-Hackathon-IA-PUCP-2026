# BurrosMX DATA05 — Interacciones controladas

Partir de la rama ml/burrosmx-data03 (incluye DATA01, DATA03 y FUSION04).
No modificar entrenadores anteriores ni ejecutar dos colas GPU a la vez.
No hay FULL, exportación al test ni subida automática a Kaggle en este paquete.

## Piloto (24 corridas, semilla 0, F2/F1)

| Variante | Control | Salidas utilizables |
|---|---|---|
| warp_fp32 | DATA03 Warp dual AMP | RH T U V |
| warp_pcgrad | warp_fp32 | RH T U V |
| warp_thermo | DATA03 Warp dual | RH T |
| warp_temp | DATA03 Warp dual | T |
| warp_ssl4 | DATA03 Warp dual (8 SSL) | RH T U V |
| warp_ssl16 | DATA03 Warp dual (8 SSL) | RH T U V |
| warp_branches | DATA03 Warp dual | RH T U V |
| moe_weak | DATA01 MoE spacetime (70% maestro) | U V |
| moe_weakmatched | moe_weak (maestro convencional completo) | U V |
| moe_weakoof | moe_weakmatched (misma cobertura) | U V |
| moe_weightedv | DATA03 MoE stweighted45 | V |
| moe_plain | DATA01 MoE spacetime | U V |

Distillation alpha in the existing trainer is the WRF weight, not the teacher weight.
Weak = 70% WRF + 30% teacher. Uncovered rows use WRF. The two R16 arrays
must have identical coverage, and the trainer rejects finite teacher values outside fit.
Matched coverage uses the original teacher on those rows, not OOF. The code assumes
provenance from the original R16 manifest; checks do not independently prove provenance.

PCGrad: two tasks RH/T and U/V. Each uses exactly the previous normalized metric
and multiscale loss. Project both conflicting gradients against the other original
gradient, then average. No AMP in BOTH PCGrad and its paired control (TF32 flags
remain as in the original trainer). Log mean cosine and conflict fraction per epoch.
This is a two-task variant, not a guaranteed exact reproduction of P17B.
Dual branches: split lag-major global/anomaly channels, independent half-width
conv stems, concatenate and mix with 1x1 conv, then original encoder tail. Changes
parameterization/capacity, not a pure preprocessing ablation. SSL target remains the
first 4 channels per lag, global-normalized GFS (like DATA03 dual). No dedicated
anomaly reconstruction target is introduced here.

## Stress test temporal (10 corridas, semilla 0, F4/F6)

F4: Apr 1–15; F6: May 1–15; same 24h purge and strictly earlier fit.
Five Warp variants: dual control, no-AMP control, PCGrad, thermodynamic specialist,
two-branch encoder. These windows have appeared in past investigations and are not
independent blind holdouts. Their role is stress diagnosis, not weight optimization.
MoE excluded from F4/F6 until appropriate teacher provenance is established.

## Run

Use the model worktree C:\Proyectos\BurrosMX-ML and existing $python interpreter.

```
& $python train/test_data05.py
& $python train/ronda_data05.py --dry-run
& $python train/ronda_data05.py --stage temporal --dry-run
& $python -u train/ronda_data05.py --bs 8 --threads 4 --min-ram 6 --hours 24
& $python -u train/ronda_data05.py --stage temporal --bs 8 --threads 4 --min-ram 6 --hours 24
```

The runner validates CUDA, ml branch, dataset and required teachers before training.
It is serial, skips complete runs (same batch/threads), stops on failures and resumes
via existing epoch checkpoints. Do not run multiple queues over train/runs.
Optional `--variants`, `--folds`, `--seeds` to confirm specific hypotheses after audit.
Keep controls for any changed batch/threads under different names. `--hours` limits
starting new runs, not the duration of a currently executing training process.
`--resumen` produces `train/runs/data05_individual.csv` and `data05_paired.csv`.
Missing paired controls are reported. Only mask-valid outputs are scored for a specialist.

Tests: synthetic analytic PCGrad checks; fit-only normalization invariance, full spatial
forward/backward and SSL on a small real time subset; reduced end-to-end CPU runs of
PCGrad, branches, weak OOF with a synthetic partial teacher. No full CUDA run validated.
No fine-tuning, uncertainty weighting, or automatic final model selection yet.
