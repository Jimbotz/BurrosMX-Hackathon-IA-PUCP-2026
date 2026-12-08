# BurrosMX — Ronda 8

Rama `ml/burrosmx-r8`, creada desde `ml/burrosmx-r6` + el código R7 del ZIP del compañero (commit aparte, sin cambios). R8 **no repite** familias de R1–R7: agrega una hipótesis física nueva sobre las familias con mejor evidencia de R6 (MoE, operador, warping). Mismo protocolo forward, misma métrica fija oficial en horas Kaggle y mismos artefactos, para integrarse al ensamble adaptativo existente (`adaptativo_r*.py`).

## Hipótesis

El viento a 10 m del WRF y la humedad responden al **producto** entre el flujo de gran escala y la pendiente: ascenso forzado, canalización y bloqueo. El cuello de botella del ensamble R6 es el viento (ratio F0: V 0.71, U 0.58; RH 0.33, T 0.40). Una CNN no construye fácilmente esos productos a partir de canales separados (viento GFS interpolado por un lado, relieve por otro), así que se los damos explícitos a 3 km (`modelo_r8.py`):

- `--oro_r8` (5 canales dinámicos, solo GFS en la hora t): ascenso orográfico `w = U·∂h/∂x + V·∂h/∂y` con el relieve suavizado a 3, 15 y 33 km; viento GFS hacia arriba de la ladera y a lo largo de la curva de nivel (relieve a 15 km). Normalizados con estadísticas del train del fold; se guardan en `stats.npz` (`mu_o`, `sd_o`).
- `--terrain_r8` (7 canales estáticos): curvatura a 9 y 27 km, profundidad de valle (máximo local − altura) a 27 y 63 km, pendiente y orientación del relieve suavizado a 33 km.

## Configuraciones (7 × 3 folds = 21 validaciones)

| Nombre | Qué prueba |
|---|---|
| `r8_moe_ctrl` | **Control:** `r6_moe` exacto en otra GPU (RTX 2060). Mide la variación por hardware/semilla antes de atribuir mejoras |
| `r8_moe_oro` | MoE + orografía |
| `r8_operator_oro` | Operador (rango 64) + orografía |
| `r8_warp_oro` | Warping + orografía |
| `r8_moe_terrain` | MoE + relieve ampliado |
| `r8_moe_oroterr` | MoE + ambos |
| `r8_moe_oro_wind` | MoE + orografía, especialista en viento (`--vw .25 .25 1.5 1.5`) para el ensamble por variable |

Base: la `BASE` de R6 sin cambios (`--base interp --bias_days 14 --lags -3…3 --feats vap daily wind --loss metric --epochs 22 --swa_from 12 --width 48 --amp --static_plus --init --hour_onehot --lr .0015`, batch 8).

## Ejecutar (Linux/WSL con CUDA)

```bash
python train/test_r8.py                 # R8 = R7 sin opciones nuevas; orientación física; formas
python train/ronda8.py --dry-run
nohup python -u train/ronda8.py > train/runs/ronda8.out 2>&1 < /dev/null &
python train/ronda8.py --resumen        # tabla F0/F1/F2/media
python -u train/ronda8.py --mode full --names <las que entren al ensamble>
```

Cola secuencial y reanudable (se salta lo que tiene `DONE`; los `resume.ckpt` de exp_r7 siguen funcionando). Cada corrida deja `console.log` en su carpeta.

## Integración con el ensamble

Las carpetas `r8_*_f{0,1,2}` y `full_r8_*` tienen el mismo formato que R6/R7. Para evaluarlas en el ensamble adaptativo hay que agregarlas al pool de `adaptativo_r7.py` (o un `adaptativo_r8.py`) en la máquina que tiene los runs R1–R7. Inferencia de producto: `modelo_r8.Corrida8(carpeta).predecir(X, t)`; paridad verificada contra `test_pred.npy` (diferencia 0 en CPU).

## Verificado / no verificado

- `train/test_r8.py`: con `--oro_r8`/`--terrain_r8` apagados, los pesos iniciales son idénticos a R7 (moe, operator, warp); signo del ascenso orográfico y de la componente a lo largo de la curva de nivel con relieve sintético; formas.
- Corrida corta en la Mac (1 época, ancho 16): fold 2 con warp+oro+terrain y full con operator+oro+terrain; artefactos completos; paridad de `Corrida8` = 0.
- No verificado aún: resultados con el entrenamiento completo en CUDA. El operador usa `adaptive_avg_pool2d(4,3)` que no corre en MPS (Mac); en CUDA/CPU sí.
- No hay garantía de mejora. No se usan datos externos ni etiquetas de test; no se envía nada a Kaggle.
