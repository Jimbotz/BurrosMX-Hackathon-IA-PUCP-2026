"""
R10 (BurrosMX): ideas del equipo sobre la base R6/MoE (misma cola que R8, script exp_r10):
  dstd    desviación estándar temporal del GFS en ±12 h como entrada (qué tan cambiante está el tiempo)
  ms      pérdida multiescala: también el error en mapas promediados a ~9 y ~27 km ("grillas más pequeñas")
  distill destilación: objetivo = 0.5·WRF + 0.5·maestro del mismo fold (train/maestro.py, pool fijo R6/R8/R9)
  small   alumno chico (ancho 32) destilado, pensado para el producto

  python train/ronda10.py --dry-run
  nohup python -u train/ronda10.py > train/runs/ronda10.out 2>&1 < /dev/null &
"""
from ronda8 import BASE, main

DSTD = [x if x != 'wind' else 'wind dstd' for x in BASE]; DSTD = ' '.join(DSTD).split()
DIST = ['--distill_r10', 'train/runs/maestro_f{fold}.npy', '--distill_alpha', '0.5']
CFG = {
    'r10_moe_dstd':      DSTD + ['--arch_r6', 'moe'],
    'r10_moe_ms':        BASE + ['--arch_r6', 'moe', '--msloss_r10', '0.5'],
    'r10_moe_aux_ms':    BASE + ['--arch_r6', 'moe', '--aux_r9', '0.3', '--msloss_r10', '0.5'],
    'r10_moe_distill':   BASE + ['--arch_r6', 'moe'] + DIST,
    'r10_small_distill': [x if x != '48' else '32' for x in BASE] + ['--arch_r6', 'moe'] + DIST,
}

if __name__ == '__main__': main(CFG, 'exp_r10.py')
