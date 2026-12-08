"""
R13 (BurrosMX): verificación, no hipótesis nueva. r12_moe_unet_distill fue el mejor individual de la línea
(0.4898 de media, +0.0063 sobre r11_moe_distill_a3 en los 3 folds), pero salió de 9 configuraciones de R12 y la
semilla mueve ±0.0025. Misma configuración con semillas 1 y 2: si la media de las 3 semillas se sostiene, la ganancia
es real; además el promedio de semillas es un modelo de producto más estable.

  nohup python -u train/ronda13.py > train/runs/ronda13.out 2>&1 < /dev/null &
  python train/ronda13.py --resumen
"""
from ronda12 import CFG as R12
from ronda8 import main

U = R12['r12_moe_unet_distill']
CFG = {f'r13_moe_unet_distill_s{s}': U + ['--seed', str(s)] for s in (1, 2)}

if __name__ == '__main__': main(CFG, 'exp_r12.py')
