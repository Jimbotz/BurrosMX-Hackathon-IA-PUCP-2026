"""
R9 (BurrosMX): misma cola que R8 (train/ronda8.py) con exp_r9. Hipótesis en docs/INVESTIGACION_R8_R9.md:
  --sx_r9      exposición/abrigo del relieve a barlovento según el viento GFS (índice Sx de Winstral)
  --regime_r9  pondera el train hacia la mezcla de regímenes GFS de sus últimos 30 días (sin usar el test)
  --aux_r9     cabezas auxiliares que predicen el WRF en t−1 y t+1 (supervisión temporal)

  python train/ronda9.py --dry-run
  nohup python -u train/ronda9.py > train/runs/ronda9.out 2>&1 < /dev/null &
  python train/ronda9.py --resumen
"""
from ronda8 import BASE, main

CFG = {
    'r9_moe_sx':          BASE + ['--arch_r6', 'moe', '--sx_r9'],
    'r9_moe_regime':      BASE + ['--arch_r6', 'moe', '--regime_r9'],
    'r9_moe_aux':         BASE + ['--arch_r6', 'moe', '--aux_r9', '0.3'],
    'r9_moe_regime_aux':  BASE + ['--arch_r6', 'moe', '--regime_r9', '--aux_r9', '0.3'],
    'r9_moe_sx_regime':   BASE + ['--arch_r6', 'moe', '--sx_r9', '--regime_r9'],
    'r9_operator_regime': BASE + ['--arch_r6', 'operator', '--rank_r6', '64', '--regime_r9'],
}

if __name__ == '__main__': main(CFG, 'exp_r9.py')
