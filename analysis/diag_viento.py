"""
Diagnóstico del error del viento de un modelo (val_pred forward), para orientar hipótesis nuevas.
Solo horas Kaggle (00, 03, …, 21 UTC). No usa etiquetas del test.

  python analysis/diag_viento.py train/runs/r8_moe_ctrl_f0

Descompone el MSE de U y V en:
  - escala espacial: media del dominio / gran escala (>~27 km) / pequeña escala
  - tiempo: componente persistente por día (cada día = una corrida del WRF), sesgo por (hora, píxel), resto
  - velocidad vs dirección (error a lo largo / a través del viento verdadero)
y reporta el error por régimen del flujo GFS (dirección y velocidad media del dominio) y cuánto pesa cada
régimen en el train vs el test (cambio de distribución).
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1])
FIX = np.array([25.360, 2.0652, 2.6776, 2.0876])
tr, te = np.load(ROOT / 'data' / 'train.npz'), np.load(ROOT / 'data' / 'test.npz')
t_all = tr['times'].astype(str); pos = {k: i for i, k in enumerate(t_all)}
vt = np.load(run / 'val_times.npy').astype(str); P = np.load(run / 'val_pred.npy')
idx = np.array([pos[k] for k in vt]); Y = tr['Y'][idx]; X = tr['X'][idx]
h = np.array([int(k[-2:]) for k in vt]); m = h % 3 == 0
P, Y, X, vt, h = P[m], Y[m], X[m], vt[m], h[m]
E = P - Y                                                    # (n,70,35,4)
dem = np.load(ROOT / 'data' / 'static.npz')['dem']
R = {}
rmse = np.sqrt((E ** 2).mean((0, 1, 2))); R['rmse'] = dict(zip('RH T U V'.split(), rmse.round(4).tolist()))
R['score'] = float(1 - (rmse / FIX).mean())


def box(z, k):  # media móvil espacial sobre los ejes 1, 2
    zp = np.pad(z, ((0, 0), (k // 2, k // 2), (k // 2, k // 2)), mode='edge')
    return np.mean([zp[:, i:i + 70, j:j + 35] for i in range(k) for j in range(k)], 0)


for j, v in ((2, 'U'), (3, 'V')):
    e = E[..., j]; tot = (e ** 2).mean()
    dm = e.mean((1, 2), keepdims=True); ls = box(e - dm, 9); ss = e - dm - ls
    R[f'{v}_escala'] = dict(media_dominio=float((dm ** 2).mean() / tot), gran_escala=float((ls ** 2).mean() / tot),
                            pequena_escala=float((ss ** 2).mean() / tot))
    days = pd.Series(vt).str[:8].values
    dmean = np.stack([e[days == d].mean(0) for d in np.unique(days)]); dcomp = dmean[np.searchsorted(np.unique(days), days)]
    hb = np.stack([e[h == k].mean(0) for k in range(0, 24, 3)]); hcomp = hb[h // 3]
    R[f'{v}_tiempo'] = dict(sesgo_hora_pixel=float((hcomp ** 2).mean() / tot), persistente_dia=float((dcomp ** 2).mean() / tot),
                            sesgo_medio=float(e.mean() ** 2 / tot))
# velocidad vs dirección
Ut, Vt = Y[..., 2], Y[..., 3]; sp = np.hypot(Ut, Vt) + 1e-6
along = (E[..., 2] * Ut + E[..., 3] * Vt) / sp; cross = (-E[..., 2] * Vt + E[..., 3] * Ut) / sp
R['vector'] = dict(mse_a_lo_largo=float((along ** 2).mean()), mse_a_traves=float((cross ** 2).mean()),
                   sesgo_velocidad=float((np.hypot(P[..., 2], P[..., 3]) - np.hypot(Ut, Vt)).mean()),
                   desv_velocidad_pred=float(np.hypot(P[..., 2], P[..., 3]).std()), desv_velocidad_real=float(np.hypot(Ut, Vt).std()))


def regimen(Xs):  # flujo GFS medio del dominio 3x3 central de la grilla gruesa
    u, v = Xs[:, 6:11, 4:9, 2].mean((1, 2)), Xs[:, 6:11, 4:9, 3].mean((1, 2))
    ang = (np.degrees(np.arctan2(-u, -v)) + 360) % 360                     # dirección DE DONDE viene (meteorológica)
    sec = np.array(['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'])[((ang + 22.5) // 45).astype(int) % 8]
    return sec, np.hypot(u, v)


sec, spd = regimen(X)
st_tr, sp_tr = regimen(tr['X'][np.array([int(k[-2:]) % 3 == 0 for k in t_all])])
st_te, sp_te = regimen(te['X'][np.array([int(k[-2:]) % 3 == 0 for k in te['times'].astype(str)])])
q = np.quantile(sp_tr, [1 / 3, 2 / 3])
rows = []
for s in ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO']:
    k = sec == s
    rows.append(dict(sector=s, n_val=int(k.sum()), frac_train=float((st_tr == s).mean()), frac_test=float((st_te == s).mean()),
                     rmse_U=float(np.sqrt((E[k, ..., 2] ** 2).mean())) if k.any() else None,
                     rmse_V=float(np.sqrt((E[k, ..., 3] ** 2).mean())) if k.any() else None))
R['regimen_direccion'] = rows
R['regimen_velocidad'] = [dict(tercil=n, frac_train=float(((sp_tr >= a) & (sp_tr < b)).mean()), frac_test=float(((sp_te >= a) & (sp_te < b)).mean()),
                               rmse_U=float(np.sqrt((E[(spd >= a) & (spd < b), ..., 2] ** 2).mean())) if ((spd >= a) & (spd < b)).any() else None,
                               rmse_V=float(np.sqrt((E[(spd >= a) & (spd < b), ..., 3] ** 2).mean())) if ((spd >= a) & (spd < b)).any() else None)
                          for n, a, b in (('débil', 0, q[0]), ('medio', q[0], q[1]), ('fuerte', q[1], 99))]
bands = [0, 1000, 2000, 3000, 4000, 7000]
R['por_altura'] = [dict(banda=f'{a}-{b}', rmse_U=float(np.sqrt((E[:, (dem >= a) & (dem < b), 2] ** 2).mean())),
                        rmse_V=float(np.sqrt((E[:, (dem >= a) & (dem < b), 3] ** 2).mean()))) for a, b in zip(bands[:-1], bands[1:])]
R['por_hora'] = {int(k): dict(U=float(np.sqrt((E[h == k, ..., 2] ** 2).mean())), V=float(np.sqrt((E[h == k, ..., 3] ** 2).mean())))
                 for k in range(0, 24, 3)}
out = run / 'diag_viento.json'; out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
