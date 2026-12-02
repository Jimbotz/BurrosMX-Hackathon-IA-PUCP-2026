"""R15: R14 trainer + masked GFS encoder pretraining and scale-selective distillation.
The saved model architecture remains Research14; inference uses Corrida14.
Wind-only models must only be used for U and V.
"""
import argparse, json, time, os
from pathlib import Path

import sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modelo import coarse_feats, windows, hour, hour_feats, grid, interp, static_feats
from modelo_r8 import normalized_context, oro_feats, terrain_plus  # noqa: E402
from modelo_r9 import sx_feats  # noqa: E402
from modelo_r14 import build, wind_extra  # noqa: E402
from modelo_r20 import humidity_extra
from modelo_r31 import solar_exposure
from r15_objectives import (distill_target, pretrain, recent_weather_weights, same_cycle_successors,
                            wind_band_operator, wind_band_rmse)
p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--fold', type=int, default=0, help='0: 16–30 jun · 1: 1–15 jun · 2: 16–31 may')
p.add_argument('--full', action='store_true', help='entrena con todo el train (sin validación)')
p.add_argument('--base', default='clim', choices=['clim', 'interp'])  # sobre qué predice la anomalía
p.add_argument('--bias_days', type=int, default=0, help='sesgo de la base interp con los N días previos al periodo a predecir (0 = todo)')
p.add_argument('--recent_days', type=int, default=0, help='repite en cada época los N días más recientes...')
p.add_argument('--recent_rep', type=int, default=1, help='...esta cantidad de veces')
p.add_argument('--lags', type=int, nargs='+', default=[-2, -1, 0])     # horas GFS relativas a t
p.add_argument('--feats', nargs='*', default=[], choices=['wind', 'vap', 'daily', 'semana', 'dstd', 'fis', 'history', 'upstream'], help='variables compuestas del GFS')
p.add_argument('--static_plus', action='store_true', help='más relieve: TPI 3/21, pendiente, orientación')
# el WRF se reinicia cada día a las 00 UTC desde el GFS (salto en Y a las 00 UTC, ver analysis/): la hora UTC es
# el tiempo de pronóstico de esa corrida y el GFS de las 00 UTC del día es su condición inicial
p.add_argument('--hour_onehot', action='store_true', help='hora UTC en one-hot (24) además de sin/cos')
p.add_argument('--init', action='store_true', help='agrega el GFS de las 00 UTC del mismo día (condición inicial del WRF)')
p.add_argument('--width', type=int, default=64)
p.add_argument('--enc_blocks', type=int, default=1, help='bloques conv del encoder a 27 km')
p.add_argument('--attn', action='store_true', help='transformer en el nivel más bajo de la U-Net (18x9)')
p.add_argument('--xattn', action='store_true', help='atención cruzada: la grilla fina (18x9) mira a todo el GFS (17x13)')
p.add_argument('--tattn', choices=['full', 'causal'], help='atención en el tiempo sobre las horas del GFS (causal = solo <= t)')
p.add_argument('--postnorm', action='store_true', help='post-norm en las capas de atención (por defecto pre-norm)')
p.add_argument('--drop', type=float, default=0.0)
p.add_argument('--epochs', type=int, default=30)
p.add_argument('--lr', type=float, default=2e-3)
p.add_argument('--bs', type=int, default=32)
p.add_argument('--wd', type=float, default=1e-4)
p.add_argument('--loss', default='mse', choices=['mse', 'metric', 'global_rmse'])
p.add_argument('--vw', type=float, nargs=4, default=[1, 1, 1, 1], help='peso de RH T U V en la pérdida (especialistas)')
p.add_argument('--swa_from', type=int, default=0, help='promedia los pesos desde esta época (SWA); 0 = elegir la mejor época en val')
p.add_argument('--amp', action='store_true', help='precisión mixta fp16 (solo CUDA)')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--explain', action='store_true', help='importancia por permutación y errores por altura/hora en val')
p.add_argument('--convlstm', action='store_true')
p.add_argument('--swin', action='store_true')
p.add_argument('--legacy', action='store_true', help='solo para reproducir folds anteriores')
p.add_argument('--ref_train', action='store_true', help='usar denominadores del train como antes')
p.add_argument('--predict_bs', type=int, default=8)
p.add_argument('--threads', type=int, default=4)
p.add_argument('--device', default='auto', choices=['auto','cuda','cpu','mps'])
p.add_argument('--arch_r4',choices=['dynamic','dynhybrid'],default=None)
p.add_argument('--modes_r4',type=int,default=8)
p.add_argument('--depth_r4',type=int,default=4)
p.add_argument('--hour_heads_r4',action='store_true')
p.add_argument('--focus_r5',choices=['none','zero','early','late','eval'],default='none')
p.add_argument('--focus_weight',type=float,default=3.)
p.add_argument('--arch_r6', choices=['operator','day','warp','moe','pyramid','dilated','axial','filter','state','haar','varmoe','opmoe'],required=True)
p.add_argument('--day_r6',action='store_true')
p.add_argument('--rank_r6',type=int,default=32)
p.add_argument('--oro_r8', action='store_true', help='canales orográficos: viento GFS x pendiente (modelo_r8)')
p.add_argument('--terrain_r8', action='store_true', help='relieve ampliado: curvatura, valle, orientación (modelo_r8)')
p.add_argument('--sx_r9', action='store_true', help='exposición/abrigo del relieve a barlovento según el viento GFS (Sx)')
p.add_argument('--regime_r9', action='store_true', help='pondera el train hacia la mezcla de regímenes GFS de sus últimos 30 días')
p.add_argument('--aux_r9', type=float, default=0.0, help='peso de la pérdida auxiliar que predice t−1 y t+1')
p.add_argument('--msloss_r10', type=float, default=0.0, help='peso extra del error en mapas promediados a ~9 y ~27 km')
p.add_argument('--distill_r10', default='', help='npy (n_train,70,35,4) con predicciones del maestro del mismo fold (NaN = sin maestro)')
p.add_argument('--distill_alpha', type=float, default=0.5, help='objetivo = alpha·WRF + (1−alpha)·maestro')
p.add_argument('--deep_r12', default='', choices=['', 'flat', 'unet'], help='etapa fina ConvNeXt profunda o U-Net ConvNeXt (modelo_r12)')
p.add_argument('--depth_r12', type=int, default=8, help='bloques ConvNeXt con --deep_r12 flat')
p.add_argument('--emb_r12', type=int, default=0, help='canales aprendidos por celda (embebido de ubicación)')
p.add_argument('--wind_r14', choices=['none','matrix','rotation'],default='none')
p.add_argument('--film_r14',action='store_true')
p.add_argument('--teacher_wind_only',action='store_true')
p.add_argument('--ssl_epochs',type=int,default=0)
p.add_argument('--distill_band',choices=['all','low','high'],default='all')
p.add_argument('--band_k',type=int,default=9)
p.add_argument('--wind_band_weight', type=float, default=argparse.SUPPRESS,
               help='ponderación adicional del RMSE de viento entre 20 y 60 km')
p.add_argument('--wind_u_band_only', action='store_true', default=argparse.SUPPRESS,
               help='entrenar solo U en la banda de 20 a 60 km')
p.add_argument('--terrain_flow', choices=['fixed', 'aligned'], default=argparse.SUPPRESS,
               help='rama de relieve en ejes fijos o alineados con el flujo GFS')
p.add_argument('--humidity_vapor', action='store_true', default=argparse.SUPPRESS,
               help='representar la predicción de humedad mediante presión de vapor')
p.add_argument('--scale_heads', choices=['unconstrained', 'split'], default=argparse.SUPPRESS,
               help='cabezas regional y fina con separación opcional de escalas')
p.add_argument('--daily_delta', type=float, default=argparse.SUPPRESS,
               help='peso del error en diferencias WRF de tres horas dentro de la misma corrida diaria')
p.add_argument('--recent_weather', action='store_true', default=argparse.SUPPRESS,
               help='ponderar días con meteorología similar a los últimos 30 días de train')
p.add_argument('--weather_context', choices=['local', 'global'], default=argparse.SUPPRESS,
               help='atención local o de dominio completo en la malla del GFS')
p.add_argument('--warp_groups', type=int, choices=[1, 4], default=argparse.SUPPRESS,
               help='número de desplazamientos aprendidos de la malla latente')
p.add_argument('--solar_exposure', choices=['horizontal', 'terrain'], default=argparse.SUPPRESS,
               help='iluminación solar potencial derivada de fecha y relieve')
a = p.parse_args()
band_weight = getattr(a, 'wind_band_weight', 0.)
u_band_only = getattr(a, 'wind_u_band_only', False)
terrain_flow = getattr(a, 'terrain_flow', None)
humidity_vapor = getattr(a, 'humidity_vapor', False)
daily_delta = getattr(a, 'daily_delta', 0.)
solar_mode = getattr(a, 'solar_exposure', None)
assert np.isfinite(band_weight) and band_weight >= 0
assert not band_weight or (a.vw == [0, 0, 1, 1] and a.loss == 'metric')
assert not u_band_only or (
    a.vw == [0, 0, 1, 0] and a.loss == 'metric'
    and not any((band_weight, a.distill_r10, a.ssl_epochs, a.msloss_r10, a.aux_r9))
)
assert not terrain_flow or (
    a.arch_r6 == 'warp' and a.vw == [0, 0, 1, 1] and a.wind_r14 == 'none'
    and a.loss == 'metric' and not any((a.distill_r10, a.ssl_epochs, band_weight, u_band_only))
)
assert not humidity_vapor or (a.vw == [1, 1, 0, 0] and a.wind_r14 == 'none' and not terrain_flow
                              and a.loss == 'metric' and not any((a.distill_r10, a.ssl_epochs)))
assert not getattr(a, 'scale_heads', None) or a.arch_r6 == 'warp'
assert np.isfinite(daily_delta) and daily_delta >= 0
assert not daily_delta or not any((a.aux_r9, a.distill_r10, u_band_only))
assert not (getattr(a, 'recent_weather', False) and a.regime_r9)
assert not solar_mode or (a.arch_r6 == 'warp' and not any((terrain_flow, humidity_vapor)) and a.wind_r14 == 'none')
assert a.ssl_epochs>=0 and a.band_k>0 and a.band_k%2==1
assert a.distill_band=='all' or a.distill_r10
assert not a.ssl_epochs or not a.day_r6, 'SSL actual presupone contexto sin flag diario'
assert all(x>=0 for x in a.vw) and sum(a.vw)>0
assert not a.legacy and not a.ref_train
assert not a.film_r14 or a.day_r6
assert a.focus_weight>=1
assert not a.hour_heads_r4 or a.hour_onehot
assert a.swa_from > 0 and a.swa_from <= a.epochs, 'usar SWA para evitar seleccionar por val'
torch.set_num_threads(a.threads)
assert not a.explain, 'explicabilidad: usar script original'

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
if a.device != 'auto': dev = a.device
if dev == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA no disponible')
if dev == 'cuda':
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(0), flush=True)
OUT = ROOT / 'train' / 'runs' / a.name; OUT.mkdir(parents=True, exist_ok=True)
VARS = ['RH', 'T', 'U', 'V']
FOLDS = {0: ('2024061600', '2024070100'), 1: ('2024060100', '2024061600'),
         2: ('2024051600', '2024060100'), 3: ('2024050100', '2024051600')}

# ---------- data y partición temporal ----------
tr, st = (np.load(ROOT / 'data' / f) for f in ('train.npz', 'static.npz'))
Xtr, Ytr, ttr = tr['X'], tr['Y'], tr['times'].astype(str)
# CV never opens test.npz. Full computes test features for inference only.
if a.full:
    with np.load(ROOT / 'data/test.npz') as te: Xte, tte = te['X'], te['times'].astype(str)
else: Xte, tte = Xtr[:1].copy(), ttr[:1].copy()
TS = pd.to_datetime(ttr, format='%Y%m%d%H')
htr, hte = hour(ttr), hour(tte)
if a.full:
    val = np.zeros(len(ttr), bool); trn = ~val; END = TS.max() + pd.Timedelta(hours=1)
else:
    lo, hi = (pd.Timestamp(pd.to_datetime(s, format='%Y%m%d%H')) for s in FOLDS[a.fold])
    val = np.asarray((TS >= lo) & (TS < hi))
    purge = np.asarray((TS >= lo - pd.Timedelta(hours=24)) & (TS < hi + pd.Timedelta(hours=24)))
    trn = ~purge if a.legacy else np.asarray(TS < lo - pd.Timedelta(hours=24)); END = lo   # END = inicio del periodo a predecir


def recent(days):  # máscara de los `days` días de trn más cercanos (antes) al periodo a predecir
    return trn & np.asarray((TS < END) & (TS >= END - pd.Timedelta(days=days)))


# ---------- variables del GFS (27 km): ver modelo.py ----------
Ctr, Cte = coarse_feats(Xtr, ttr, a.feats), coarse_feats(Xte, tte, a.feats)
NC = Ctr.shape[-1]
NL = len(a.lags) + a.init          # horas del GFS que ve el modelo
GRID = grid(st)


# ---------- base: climatología por hora, o GFS interpolado + sesgo medio por (hora, píxel) ----------
if a.base == 'clim':
    clim = np.stack([Ytr[trn & (htr == k)].mean(0) for k in range(24)])
    Btr, Bte = clim[htr], clim[hte]
else:
    Itr, Ite = interp(Xtr, GRID), interp(Xte, GRID)
    D = Ytr - Itr
    all_b = np.stack([D[trn & (htr == k)].mean(0) for k in range(24)])
    if a.bias_days:  # la temporada cambia el sesgo (RH: +2.9 en marzo, −5.0 en junio): usar días recientes
        m = recent(a.bias_days)
        bias = np.stack([D[m & (htr == k)].mean(0) if (m & (htr == k)).any() else all_b[k] for k in range(24)])
    else:
        bias = all_b
    Btr, Bte = Itr + bias[htr], Ite + bias[hte]
scale = np.maximum((Ytr[trn] - Btr[trn]).std((0, 1, 2)),1e-6)           # por variable
mu_x, sd_x = Ctr[trn].mean((0, 1, 2)), Ctr[trn].std((0, 1, 2)) + 1e-6
mu_y, sd_y = Ytr[trn].mean((0, 1, 2)), Ytr[trn].std((0, 1, 2))

S = static_feats(st['dem'], a.static_plus)   # relieve a 3 km
if a.terrain_r8: S = np.concatenate([S, terrain_plus(st['dem'])])
if a.oro_r8:      # viento GFS x pendiente, normalizado con estadísticas de trn
    Otr, Ote = oro_feats(Xtr, st), oro_feats(Xte, st)
    mu_o, sd_o = Otr[trn].mean((0, 1, 2)), Otr[trn].std((0, 1, 2)) + 1e-6
else:
    Otr = Ote = None; mu_o = sd_o = np.zeros(0, np.float32)
if a.sx_r9:       # exposición/abrigo Sx según la dirección del viento GFS
    SXtr, SXte = sx_feats(Xtr, st), sx_feats(Xte, st)
    mu_s, sd_s = SXtr[trn].mean((0, 1, 2)), SXtr[trn].std((0, 1, 2)) + 1e-6
else:
    SXtr = SXte = None; mu_s = sd_s = np.zeros(0, np.float32)


def t32(x): return torch.tensor(x, dtype=torch.float32, device=dev)


def prep(C, t, B, O=None, SX=None, X=None):
    W = normalized_context(C,t,vars(a),mu_x,sd_x)                           # (n,L,17,13,C)
    lo = t32(W).permute(0, 1, 4, 2, 3).flatten(1, 2)                             # (n,C*L,17,13): canal = lag*C + var
    hh = t32(hour_feats(t, a.hour_onehot))                                       # (n,2 ó 26)
    hi = (B - mu_y) / sd_y
    if O is not None: hi = np.concatenate([hi, (O - mu_o) / sd_o], -1)
    if SX is not None: hi = np.concatenate([hi, (SX - mu_s) / sd_s], -1)
    if solar_mode: hi = np.concatenate([hi, solar_exposure(t, st, solar_mode == 'terrain')], -1)
    if a.wind_r14 != 'none' or terrain_flow: hi = np.concatenate([hi,wind_extra(X,st,scale)],-1)
    if humidity_vapor: hi = np.concatenate([hi, humidity_extra(B, scale)], -1)
    hi = t32(hi).permute(0, 3, 1, 2)                                             # base normalizada (+ orografía)
    return lo, hh, hi


LOtr, HHtr, HItr = prep(Ctr, ttr, Btr, Otr, SXtr, Xtr)
LOte, HHte, HIte = prep(Cte, tte, Bte, Ote, SXte, Xte)
Btr_t, Bte_t, SC = t32(Btr), t32(Bte), t32(scale)
Ytr_t = t32(Ytr)
if a.distill_r10:   # destilación: el maestro se entrenó solo con datos anteriores al fold (mismo protocolo forward)
    TEA = np.load(ROOT / a.distill_r10).astype(np.float32); assert TEA.shape == Ytr.shape, TEA.shape
    ok_t = np.isfinite(TEA).all((1, 2, 3)) & trn; print('maestro disponible en', int(ok_t.sum()), 'de', int(trn.sum()), 'horas de trn', flush=True)
    if not np.all(ok_t[trn]): raise ValueError('Maestro incompleto en train; no mezclar filas sin maestro')
    if not a.full and np.isfinite(TEA[~trn]).any(): raise ValueError('Maestro CV contiene valores fuera de train; revisar procedencia')
    alpha=np.asarray([1,1,a.distill_alpha,a.distill_alpha] if a.teacher_wind_only else [a.distill_alpha]*4,np.float32)
    target=Ytr.copy()
    for i in range(0,len(Ytr),32):
        j=np.flatnonzero(ok_t[i:i+32])+i
        if len(j):target[j]=distill_target(Ytr[j],TEA[j],alpha,a.distill_band,a.band_k)
    Ytr_t=t32(target);del target
    del TEA
use_amp = a.amp and dev == 'cuda'


def predict(model, LO, HH, HI, B, bs=None):
    bs = bs or a.predict_bs
    model.eval(); out = []
    with torch.no_grad():  # inferencia FP32, igual que Corrida del producto
        for i in range(0, len(LO), bs):
            out.append((B[i:i + bs] + model(LO[i:i + bs], HH[i:i + bs], HI[i:i + bs]).float() * SC).cpu().numpy())
    P = np.concatenate(out); P[..., 0] = P[..., 0].clip(0, 100)
    return P


# score local: misma fórmula que Kaggle, con la climatología (de trn) como referencia en val
clim_trn = np.stack([Ytr[trn & (htr == k)].mean(0) for k in range(24)])
FIXED = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)
if val.any():
    eval_mask = htr[val] % 3 == 0
    ref = np.sqrt(((clim_trn[htr[val]] - Ytr[val]) ** 2).mean((0, 1, 2)))


def score(P, Y):
    rmse = np.sqrt(((P[eval_mask] - Y[eval_mask]) ** 2).mean((0, 1, 2)))
    return float(1 - (rmse / FIXED).mean()), dict(zip(VARS, rmse.round(3).tolist()))


if val.any():
    print('base sola en val:', score(Btr[val], Ytr[val]))

model = build(vars(a), st, S).to(dev)
if a.ssl_epochs and not (OUT/'resume.ckpt').exists():
    # Recompute contexts exclusively within fit period; no WRF labels in SSL.
    # Preserve supervised random streams for paired controls.
    rng=torch.get_rng_state(); crng=torch.cuda.get_rng_state_all() if dev=='cuda' else None
    ts_fit=ttr[trn]; cs_fit=coarse_feats(Xtr[trn],ts_fit,a.feats)
    ws=normalized_context(cs_fit,ts_fit,vars(a),mu_x,sd_x)
    xs=t32(ws).permute(0,1,4,2,3).flatten(1,2);del ws,cs_fit
    pretrain(model,xs,a.ssl_epochs,max(a.bs,16),a.lr);del xs
    torch.set_rng_state(rng)
    if crng is not None:torch.cuda.set_rng_state_all(crng)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
REF = t32(np.sqrt(((clim_trn[htr[trn]] - Ytr[trn]) ** 2).mean((0, 1, 2))))  # RMSE de la climatología en trn


if not a.ref_train: REF = t32(FIXED)
VW = t32(np.array(a.vw) / np.mean(a.vw))
wind_band = wind_band_operator(st['wrf_lats'], st['wrf_lons'], dev) if band_weight or u_band_only else None
if a.loss == 'global_rmse':
    # Linearize the competition RMSE around fit-only baseline errors. The
    # scale then stays fixed across batches instead of downweighting hard ones.
    fit_scored = trn & (htr % 3 == 0)
    baseline_rmse = t32(np.sqrt(np.square(Ytr[fit_scored] - Btr[fit_scored]).mean((0, 1, 2))))
    global_scale = VW * SC.square() / (2 * REF * baseline_rmse.clamp_min(1e-6))


def loss_fn(pred, y, weight):
    if a.loss == 'mse': return ((pred - y).pow(2).mul(weight).mean((0, 1, 2)) * VW).mean()
    if a.loss == 'global_rmse': return ((pred - y).pow(2).mul(weight).mean((0, 1, 2)) * global_scale).mean()
    return (((pred - y) * SC).pow(2).mul(weight).mean((0, 1, 2)).add(1e-8).sqrt() / REF * VW).mean()


focus={'none':np.zeros(len(htr),bool),'zero':htr==0,'early':(htr>0)&(htr<12),'late':htr>=12,'eval':htr%3==0}[a.focus_r5]
wnp=np.where(focus,a.focus_weight,1.).astype(np.float32)
if a.regime_r9:   # régimen GFS (8 sectores × 3 terciles de velocidad), objetivo = mezcla de los últimos 30 días del train
    gu, gv = Xtr[:, 6:11, 4:9, 2].mean((1, 2)), Xtr[:, 6:11, 4:9, 3].mean((1, 2))
    sec = (((np.degrees(np.arctan2(-gu, -gv)) + 360) % 360 + 22.5) // 45).astype(int) % 8
    gs = np.hypot(gu, gv); reg = sec * 3 + np.digitize(gs, np.quantile(gs[trn], [1 / 3, 2 / 3]))
    p_all = np.bincount(reg[trn], minlength=24) + 1.0; p_rec = np.bincount(reg[recent(30)], minlength=24) + 1.0
    wr = np.clip(((p_rec / p_rec.sum()) / (p_all / p_all.sum()))[reg], 0.3, 3.0); wr = wr / wr[trn].mean()
    wnp = (wnp * wr).astype(np.float32); print('pesos por régimen (min, media, max en trn):', wr[trn].min().round(2), 1.0, wr[trn].max().round(2), flush=True)
if getattr(a, 'recent_weather', False):
    wr = recent_weather_weights(Xtr, ttr, trn, recent(30))
    wnp *= wr
    print('pesos por clima reciente (min, media, max en trn):',
          wr[trn].min().round(3), wr[trn].mean().round(3), wr[trn].max().round(3), flush=True)
weights=t32(wnp)
TSP = {k: i for i, k in enumerate(TS)}   # vecinos t−1 y t+1 dentro de trn, para la pérdida auxiliar
PREV = np.array([TSP.get(k - pd.Timedelta(hours=1), -1) for k in TS]); NEXT = np.array([TSP.get(k + pd.Timedelta(hours=1), -1) for k in TS])
PREV[(PREV >= 0) & ~trn[np.maximum(PREV, 0)]] = -1; NEXT[(NEXT >= 0) & ~trn[np.maximum(NEXT, 0)]] = -1
next_cycle = same_cycle_successors(ttr, trn) if daily_delta else None
itr = np.where(trn)[0]
if a.recent_rep > 1 and a.recent_days:  # sobremuestrea lo más parecido (en temporada) al periodo a predecir
    itr = np.concatenate([itr] + [np.where(recent(a.recent_days))[0]] * (a.recent_rep - 1))
steps = a.epochs * int(np.ceil(len(itr) / a.bs))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
swa = torch.optim.swa_utils.AveragedModel(model) if a.swa_from else None
vi = torch.tensor(np.where(val)[0], device=dev)
best, best_ep, best_state, t0 = -9e9, -1, None, time.time()
checkpoint = OUT / 'resume.ckpt'
start_ep = 0
if checkpoint.exists():
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['args'] != vars(a): raise ValueError('Configuración distinta: usa otro --name o los mismos argumentos')
    model.load_state_dict(state['model']); opt.load_state_dict(state['opt']); sched.load_state_dict(state['sched']); scaler.load_state_dict(state['scaler']); swa.load_state_dict(state['swa'])
    np.random.set_state(state['numpy']); torch.set_rng_state(state['torch']); itr = state['itr']
    if dev == 'cuda' and state['cuda'] is not None: torch.cuda.set_rng_state_all(state['cuda'])
    start_ep = state['ep']; print('Reanudando desde época', start_ep, flush=True)
for ep in range(start_ep, a.epochs):
    model.train(); np.random.shuffle(itr)
    for i in range(0, len(itr), a.bs):
        bi = itr[i:i + a.bs]; b = torch.tensor(bi, device=dev)
        y = (Ytr_t[b] - Btr_t[b]) / SC
        with torch.autocast('cuda', torch.float16, enabled=use_amp):
            pred = model(LOtr[b], HHtr[b], HItr[b])
            ap = model.aux_pred() if a.aux_r9 > 0 else None
        ww=weights[b]; ww=(ww/ww.mean())[:,None,None,None]
        if u_band_only:
            u_error = (pred[..., 2:3].float() - y[..., 2:3]) * (SC[2:3] / REF[2:3])
            loss = wind_band_rmse(u_error, ww, wind_band)
        else:
            loss = loss_fn(pred.float(), y, ww)
        if band_weight:
            uv_error = (pred[..., 2:].float() - y[..., 2:]) * (SC[2:] / REF[2:])
            loss = loss + band_weight * wind_band_rmse(uv_error, ww, wind_band)
        if daily_delta:
            paired = next_cycle[bi]
            present = paired >= 0
            if present.any():
                later = torch.as_tensor(paired[present], device=dev)
                earlier = torch.as_tensor(np.flatnonzero(present), device=dev)
                with torch.autocast('cuda', torch.float16, enabled=use_amp):
                    next_pred = model(LOtr[later], HHtr[later], HItr[later])
                next_y = (Ytr_t[later] - Btr_t[later]) / SC
                pair_weight = ww[earlier]
                loss = loss + daily_delta * loss_fn(
                    next_pred.float() - pred[earlier].float(), next_y - y[earlier], pair_weight / pair_weight.mean()
                )
        if a.msloss_r10 > 0:   # mismas unidades normalizadas, en mapas promediados (3x3 ≈ 9 km, 9x9 ≈ 27 km)
            for k in (3, 9):
                pool = lambda z: F.avg_pool2d(z.permute(0, 3, 1, 2), k, ceil_mode=True).permute(0, 2, 3, 1)
                loss = loss + a.msloss_r10 / 2 * loss_fn(pool(pred.float()), pool(y), ww)
        if ap is not None:   # cabezas auxiliares: anomalía de t−1 y t+1 (descartadas en inferencia)
            for k, NB in enumerate((PREV, NEXT)):
                j = NB[bi]; ok = j >= 0
                if ok.any():
                    jt = torch.tensor(j[ok], device=dev); okt = torch.tensor(ok, device=dev)
                    loss = loss + a.aux_r9 / 2 * loss_fn(ap.float()[okt][..., 4 * k:4 * k + 4], (Ytr_t[jt] - Btr_t[jt]) / SC, ww[okt])
        if not torch.isfinite(loss): raise FloatingPointError('loss no finita')
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if val.any():
        sc, pv = score(predict(model, LOtr[vi], HHtr[vi], HItr[vi], Btr_t[vi]), Ytr[val])
        if sc > best: best, best_ep = sc, ep + 1
        print(f'ep {ep + 1:02d} · val {sc:.4f} · {pv} · {time.time() - t0:.0f}s', flush=True)
    if swa and ep + 1 >= a.swa_from: swa.update_parameters(model)
    state = dict(args=vars(a), ep=ep+1, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), swa=swa.state_dict(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if dev=='cuda' else None, itr=itr)
    torch.save(state, OUT / 'resume.tmp'); os.replace(OUT / 'resume.tmp', checkpoint)
    if not val.any(): print(f'ep {ep+1}/{a.epochs} · {time.time()-t0:.0f}s', flush=True)

if swa: model = swa.module                       # pesos promediados: sin mirar val, sirve igual en --full
elif best_state: model.load_state_dict(best_state)  # ponytail: elegir la mejor época con val es optimista
torch.save(model.state_dict(), OUT / 'model.pt')
# lo que el producto necesita para reproducir este modelo con el GFS de Open-Meteo (ver app/modelo.py)
np.savez(OUT / 'stats.npz', mu_x=mu_x, sd_x=sd_x, mu_y=mu_y, sd_y=sd_y, scale=scale, static=S, mu_o=mu_o, sd_o=sd_o, mu_s=mu_s, sd_s=sd_s,
         base=clim if a.base == 'clim' else bias)   # (24,70,35,4): climatología o sesgo por hora
json.dump(vars(a), open(OUT / 'args.json', 'w'))
if a.full: np.save(OUT / 'test_pred.npy', predict(model, LOte, HHte, HIte, Bte_t))   # submission: train/ensemble.py

row = dict(name=a.name, args=vars(a), best_val=round(best, 4), best_epoch=best_ep, minutes=round((time.time() - t0) / 60, 1))
if val.any():
    Pv = predict(model, LOtr[vi], HHtr[vi], HItr[vi], Btr_t[vi]); np.save(OUT / 'val_pred.npy', Pv)
    sc, row['per_var_rmse'] = score(Pv, Ytr[val]); row['val'] = round(sc, 6); row['legacy_metric'] = float(1 - (np.sqrt(((Pv-Ytr[val])**2).mean((0,1,2))) / ref).mean()); row['protocol'] = 'legacy' if a.legacy else 'forward'; np.save(OUT / 'val_times.npy', ttr[val])   # score del modelo guardado


(OUT / 'result.json').write_text(json.dumps(row, indent=2))
print('RESULTADO', json.dumps(row), flush=True)
(OUT / 'DONE').write_text('ok')
checkpoint.unlink(missing_ok=True)
