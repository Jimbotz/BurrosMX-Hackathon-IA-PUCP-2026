"""
R11 (BurrosMX): la destilación de R10 fue la única hipótesis que ganó en los 3 folds (r10_moe_distill 0.4812 de media
contra 0.4757 de r8_moe_ctrl, +0.0055 en F2, F1 y F0). R11 pone a prueba esa ganancia:
  · robustez: misma configuración con otra semilla (s9), para descartar suerte;
  · dosis: alpha 0.3 / 0.7 (objetivo = alpha·WRF + (1−alpha)·maestro), para ver si la curva tiene sentido;
  · transferencia: la misma destilación en otras familias del campeón (operador largo, warp, dilated, pyramid),
    para ganar diversidad en el ensamble, no solo un MoE mejor.
Mismo maestro por fold (train/maestro.py, pool fijo en maestro_pool.txt) y mismo protocolo forward.

  nohup python -u train/ronda11.py > train/runs/ronda11.out 2>&1 < /dev/null &
  python train/ronda11.py --resumen
"""
from ronda8 import BASE, main


def v(opts, **kw):   # cambia el valor de --k (o lo agrega) sin tocar el resto
    o = list(opts)
    for k, x in kw.items():
        k = '--' + k
        if k in o: o[o.index(k) + 1] = str(x)
        else: o += [k, str(x)]
    return o


DIST = ['--distill_r10', 'train/runs/maestro_f{fold}.npy']
MOE = BASE + ['--arch_r6', 'moe'] + DIST
CFG = {
    'r11_moe_distill_s9':   v(MOE, seed=9, distill_alpha=.5),
    'r11_moe_distill_a3':   v(MOE, distill_alpha=.3),
    'r11_moe_distill_a7':   v(MOE, distill_alpha=.7),
    'r11_operator_distill': v(BASE, epochs=35, swa_from=20, lr=.001) + ['--arch_r6', 'operator', '--rank_r6', '48'] + v(DIST, distill_alpha=.5),
    'r11_warp_distill':     BASE + ['--arch_r6', 'warp'] + v(DIST, distill_alpha=.5),
    'r11_dilated_distill':  BASE + ['--arch_r6', 'dilated'] + v(DIST, distill_alpha=.5),
    'r11_pyramid_distill':  BASE + ['--arch_r6', 'pyramid'] + v(DIST, distill_alpha=.5),
}

if __name__ == '__main__': main(CFG, 'exp_r10.py')
