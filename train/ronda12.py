"""
R12 (BurrosMX): lo que no se había probado, sobre el MoE (familia de control) y aislado contra r8_moe_ctrl:
  · compuestas físicas del GFS (--feats fis): log de velocidad y de presión de vapor, vorticidad, divergencia,
    advección de T y de RH, log |∇T|. Hipótesis: marcan zonas de convergencia y frentes que mueven el error local;
  · más profundidad a 3 km: 8 bloques ConvNeXt (7x7) en lugar de 3 bloques 3x3, o U-Net ConvNeXt de 3 niveles.
    Hipótesis: el 50% del error del viento es de escala chica y la etapa fina actual es muy corta;
  · embebido aprendido por celda (16 canales): la respuesta de cada valle al flujo, más allá del sesgo por hora;
  · lo mismo con destilación α = 0.3 (¿se suma a la destilación?). R11 eligió α = 0.3 por F1 (0.4712 contra 0.4708
    y 0.4629 con α = 0.5 y 0.4672 con α = 0.7) y la destilación mejoró 5 de 5 familias (+0.004 a +0.008);
  · α = 0.1 para cerrar la curva de dosis;
  · destilación de 2.ª generación: maestro2 = pool del maestro + alumnos destilados de R10/R11 con α = 0.5,
    fijado por regla antes de ver resultados (train/runs/maestro2_pool.txt); el alumno usa α = 0.3.

  nohup python -u train/ronda12.py > train/runs/ronda12.out 2>&1 < /dev/null &
  python train/ronda12.py --resumen
"""
from ronda8 import BASE, main

FIS = ' '.join(x if x != 'wind' else 'wind fis' for x in BASE).split()
MOE, FMOE = BASE + ['--arch_r6', 'moe'], FIS + ['--arch_r6', 'moe']
DEEP, UNET, EMB = ['--deep_r12', 'flat', '--depth_r12', '8'], ['--deep_r12', 'unet'], ['--emb_r12', '16']
DIST = ['--distill_r10', 'train/runs/maestro_f{fold}.npy', '--distill_alpha', '0.3']
DIST2 = ['--distill_r10', 'train/runs/maestro2_f{fold}.npy', '--distill_alpha', '0.3']
CFG = {
    'r12_moe_fis':          FMOE,
    'r12_moe_deep':         MOE + DEEP,
    'r12_moe_unet':         MOE + UNET,
    'r12_moe_emb':          MOE + EMB,
    'r12_moe_fis_distill':  FMOE + DIST,
    'r12_moe_deep_distill': MOE + DEEP + DIST,
    'r12_moe_unet_distill': MOE + UNET + DIST,
    'r12_moe_distill_a1':   MOE + DIST[:-1] + ['0.1'],
    'r12_moe_born2':        MOE + DIST2,
}

if __name__ == '__main__': main(CFG, 'exp_r12.py')
