"""R17: R16 trainer with training-only robust weighting and wind speed loss.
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
from modelo_r14 import wind_extra
from data05_features import build, fit_base, apply_base, fit_norm, context as data_context, MODES
from data05_objectives import task_losses, pcgrad  # noqa: E402
from r15_objectives import distill_target, pretrain
from io_retry_r16 import replace_retry, cleanup_checkpoint
from r17_objectives import weights_from_train, speed_loss
p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--fold', type=int, default=0, help='0: 16–30 jun · 1: 1–15 jun · 2: 16–31 may')
p.add_argument('--full', action='store_true', help='entrena con todo el train (sin validación)')
p.add_argument('--base', default='clim', choices=['clim', 'interp'])  # sobre qué predice la anomalía
p.add_argument('--bias_days', type=int, default=0, help='sesgo de la base interp con los N días previos al periodo a predecir (0 = todo)')
p.add_argument('--recent_days', type=int, default=0, help='repite en cada época los N días más recientes...')
p.add_argument('--recent_rep', type=int, default=1, help='...esta cantidad de veces')
p.add_argument('--lags', type=int, nargs='+', default=[-2, -1, 0])     # horas GFS relativas a t
p.add_argument('--feats', nargs='*', default=[], choices=['wind', 'vap', 'daily', 'semana', 'dstd', 'fis'], help='variables compuestas del GFS')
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
p.add_argument('--loss', default='mse', choices=['mse', 'metric'])  # metric = promedio de RMSE_v / RMSE_clim_v, como Kaggle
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
p.add_argument('--focus_r5',choices=['none','zero','early','late','eval','v21','rh0912'],default='none')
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
p.add_argument("--partial_teacher", action="store_true", help="R16 cross-fit: filas sin maestro usan WRF real")
p.add_argument('--robust_r17', choices=['none','group','recent'], default='none')
p.add_argument('--speed_r17', type=float, default=0.)
p.add_argument("--data01",choices=MODES,default="control")
p.add_argument("--scale_heads",action="store_true")
p.add_argument("--pcgrad",action="store_true")
p.add_argument("--dual_encoder",action="store_true")
p.add_argument('--grad24', type=float, default=0.)
p.add_argument('--base24', choices=['default','ridgeall','ridge30'], default='default')
p.add_argument('--warm55',default='')
a = p.parse_args()
assert not a.pcgrad or (a.arch_r6=="warp" and not a.amp and a.loss=="metric" and a.vw==[1,1,1,1] and not a.speed_r17 and not a.aux_r9)
assert not a.dual_encoder or (a.arch_r6=="warp" and a.data01=="dual")
assert a.base=="interp" and not a.day_r6
assert a.full and not a.pcgrad and not a.dual_encoder, "FULL only: audited Warp/MoE variants"
assert not a.explain
assert a.speed_r17>=0
assert not a.speed_r17 or (a.vw[2]>0 and a.vw[3]>0)
assert not a.regime_r9 or a.robust_r17=='none' 
assert not a.partial_teacher or a.distill_r10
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
FOLDS = {0: ('2024061600', '2024070100'), 1: ('2024060100', '2024061600'), 2: ('2024051600', '2024060100'), 3: ('2024031600','2024040100'), 4: ('2024040100','2024041600'), 5: ('2024041600','2024050100'), 6: ('2024050100','2024051600')}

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
Itr, Ite = interp(Xtr, GRID), interp(Xte, GRID)
base_state=fit_base(Xtr,Itr,Ytr,ttr,trn,END,a.data01 if a.base24=='default' else a.base24,a.bias_days)
Btr=apply_base(Xtr,Itr,ttr,base_state); Bte=apply_base(Xte,Ite,tte,base_state)
del Itr,Ite
scale = np.maximum((Ytr[trn] - Btr[trn]).std((0,1,2)),1e-6)
norm_state=fit_norm(Ctr,ttr,trn,a.data01)
mu_x,sd_x=norm_state['mu_x'],norm_state['sd_x']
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
    W = data_context(C,t,vars(a),norm_state)                           # (n,L,17,13,C)
    lo = t32(W).permute(0, 1, 4, 2, 3).flatten(1, 2)                             # (n,C*L,17,13): canal = lag*C + var
    hh = t32(hour_feats(t, a.hour_onehot))                                       # (n,2 ó 26)
    hi = (B - mu_y) / sd_y
    if O is not None: hi = np.concatenate([hi, (O - mu_o) / sd_o], -1)
    if SX is not None: hi = np.concatenate([hi, (SX - mu_s) / sd_s], -1)
    if a.wind_r14 != 'none': hi = np.concatenate([hi,wind_extra(X,st,scale)],-1)
    hi = t32(hi).permute(0, 3, 1, 2)                                             # base normalizada (+ orografía)
    return lo, hh, hi


LOtr, HHtr, HItr = prep(Ctr, ttr, Btr, Otr, SXtr, Xtr)
LOte, HHte, HIte = prep(Cte, tte, Bte, Ote, SXte, Xte)
Btr_t, Bte_t, SC = t32(Btr), t32(Bte), t32(scale)
Ytr_t = t32(Ytr)
if a.distill_r10:   # destilación: el maestro se entrenó solo con datos anteriores al fold (mismo protocolo forward)
    TEA = np.load(ROOT / a.distill_r10).astype(np.float32); assert TEA.shape == Ytr.shape, TEA.shape
    ok_t = np.isfinite(TEA).all((1, 2, 3)) & trn; print('maestro disponible en', int(ok_t.sum()), 'de', int(trn.sum()), 'horas de trn', flush=True)
    if a.partial_teacher:
        if ok_t.sum() < .2 * trn.sum(): raise ValueError('Cobertura cross-fit menor a 20%')
        finite=np.isfinite(TEA); assert np.all(finite.any((1,2,3))==finite.all((1,2,3))), 'Fila de maestro parcialmente finita'
    elif not np.all(ok_t[trn]): raise ValueError('Maestro incompleto en train; no mezclar filas sin maestro')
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

def replay_check(local, historical):
    if local.shape != historical.shape or local.ndim != 4 or local.shape[-1] != 4:
        raise RuntimeError('FOCUS55: parent shape mismatch')
    if not np.isfinite(local).all() or not np.isfinite(historical).all():
        raise RuntimeError('FOCUS55: nonfinite parent prediction')
    diff = np.abs(local.astype(np.float64)-historical.astype(np.float64))
    rmse = np.sqrt(np.mean(diff**2,axis=(0,1,2)))
    maxima = diff.max(axis=(0,1,2))
    normalized = rmse / np.array([25.360,2.0652,2.6776,2.0876])
    diagnostic = dict(rms=rmse.tolist(),max_abs=maxima.tolist(),normalized_rms=normalized.tolist(),global_rms=float(np.sqrt(np.mean(diff**2))))
    print('FOCUS55 parent replay diagnostics',json.dumps(diagnostic),flush=True)
    if np.any(normalized > .002) or np.any(maxima > np.array([.05,.03,.03,.03])):
        raise RuntimeError('FOCUS55: parent replay outside bounded tolerance '+json.dumps(diagnostic))
    return diagnostic

if a.warm55:
    warm=Path(a.warm55)
    # Same fold, same preprocessing, same architecture. Only loss and training schedule change.
    current=dict(mu_x=mu_x,sd_x=sd_x,mu_y=mu_y,sd_y=sd_y,scale=scale,static=S,mu_o=mu_o,sd_o=sd_o,mu_s=mu_s,sd_s=sd_s,**base_state,**{k:v for k,v in norm_state.items() if k not in ('mu_x','sd_x')})
    with np.load(warm/'stats.npz',allow_pickle=False) as saved:
        if set(saved.files)!=set(current): raise RuntimeError('FOCUS55: parent preprocessing keys differ')
        for key,value in current.items():
            x,y=np.asarray(saved[key]),np.asarray(value)
            same=x.shape==y.shape and (np.allclose(x,y,rtol=2e-5,atol=2e-5) if x.dtype.kind in 'fciub' and y.dtype.kind in 'fciub' else np.array_equal(x,y))
            if not same: raise RuntimeError('FOCUS55: parent preprocessing differs: '+key)
    model.load_state_dict(torch.load(warm/'model.pt',map_location='cpu',weights_only=True),strict=True)
    if val.any():
        with np.load(warm/'compact.npz',allow_pickle=False) as ref55:
            if not np.array_equal(ref55['times'].astype(str),ttr[val][eval_mask]): raise RuntimeError('FOCUS55: parent times differ')
            parent55=predict(model,LOtr[torch.tensor(np.where(val)[0],device=dev)],HHtr[torch.tensor(np.where(val)[0],device=dev)],HItr[torch.tensor(np.where(val)[0],device=dev)],Btr_t[torch.tensor(np.where(val)[0],device=dev)])[eval_mask]
            replay55=replay_check(parent55,ref55['pred'])
            np.savez_compressed(OUT/'parent_local.npz',times=ttr[val][eval_mask],pred=parent55)
            (OUT/'parent_replay.json').write_text(json.dumps(replay55,indent=2))
            print('FOCUS55 parent inference verified; using local paired baseline',flush=True)
    print('FOCUS55 warm-start verified',warm,flush=True)

if a.ssl_epochs and not (OUT/'resume.ckpt').exists():
    # Recompute contexts exclusively within fit period; no WRF labels in SSL.
    # Preserve supervised random streams for paired controls.
    rng=torch.get_rng_state(); crng=torch.cuda.get_rng_state_all() if dev=='cuda' else None
    ts_fit=ttr[trn]; cs_fit=coarse_feats(Xtr[trn],ts_fit,a.feats)
    ws=data_context(cs_fit,ts_fit,vars(a),norm_state)
    xs=t32(ws).permute(0,1,4,2,3).flatten(1,2);del ws,cs_fit
    pretrain(model,xs,a.ssl_epochs,a.bs,a.lr);del xs
    torch.set_rng_state(rng)
    if crng is not None:torch.cuda.set_rng_state_all(crng)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
REF = t32(np.sqrt(((clim_trn[htr[trn]] - Ytr[trn]) ** 2).mean((0, 1, 2))))  # RMSE de la climatología en trn


if not a.ref_train: REF = t32(FIXED)
VW = t32(np.array(a.vw) / np.mean(a.vw))


def loss_fn(pred, y, weight):
    if a.loss == 'mse': return ((pred - y).pow(2).mul(weight).mean((0, 1, 2)) * VW).mean()
    return (((pred - y) * SC).pow(2).mul(weight).mean((0, 1, 2)).add(1e-8).sqrt() / REF * VW).mean()


focus={'none':np.zeros(len(htr),bool),'zero':htr==0,'early':(htr>0)&(htr<12),'late':htr>=12,'eval':htr%3==0,'v21':(htr>=20)&(htr<=22),'rh0912':(htr>=8)&(htr<=13)}[a.focus_r5]
wnp=np.where(focus,a.focus_weight,1.).astype(np.float32)
if a.regime_r9:   # régimen GFS (8 sectores × 3 terciles de velocidad), objetivo = mezcla de los últimos 30 días del train
    gu, gv = Xtr[:, 6:11, 4:9, 2].mean((1, 2)), Xtr[:, 6:11, 4:9, 3].mean((1, 2))
    sec = (((np.degrees(np.arctan2(-gu, -gv)) + 360) % 360 + 22.5) // 45).astype(int) % 8
    gs = np.hypot(gu, gv); reg = sec * 3 + np.digitize(gs, np.quantile(gs[trn], [1 / 3, 2 / 3]))
    p_all = np.bincount(reg[trn], minlength=24) + 1.0; p_rec = np.bincount(reg[recent(30)], minlength=24) + 1.0
    wr = np.clip(((p_rec / p_rec.sum()) / (p_all / p_all.sum()))[reg], 0.3, 3.0); wr = wr / wr[trn].mean()
    wnp = (wnp * wr).astype(np.float32); print('pesos por régimen (min, media, max en trn):', wr[trn].min().round(2), 1.0, wr[trn].max().round(2), flush=True)
wr17, robustness_info=weights_from_train(Xtr,TS.to_numpy(),trn,a.robust_r17)
wnp*=wr17
(OUT/'robustness.json').write_text(json.dumps(robustness_info,indent=2))
print('R17 training weights',robustness_info,flush=True)
weights=t32(wnp)
TSP = {k: i for i, k in enumerate(TS)}   # vecinos t−1 y t+1 dentro de trn, para la pérdida auxiliar
PREV = np.array([TSP.get(k - pd.Timedelta(hours=1), -1) for k in TS]); NEXT = np.array([TSP.get(k + pd.Timedelta(hours=1), -1) for k in TS])
PREV[(PREV >= 0) & ~trn[np.maximum(PREV, 0)]] = -1; NEXT[(NEXT >= 0) & ~trn[np.maximum(NEXT, 0)]] = -1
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
    pc_stats=[]
    for i in range(0, len(itr), a.bs):
        bi = itr[i:i + a.bs]; b = torch.tensor(bi, device=dev)
        y = (Ytr_t[b] - Btr_t[b]) / SC
        with torch.autocast('cuda', torch.float16, enabled=use_amp):
            pred = model(LOtr[b], HHtr[b], HItr[b])
            ap = model.aux_pred() if a.aux_r9 > 0 else None
        ww=weights[b]; ww=(ww/ww.mean())[:,None,None,None]
        loss = loss_fn(pred.float(), y, ww)
        if a.speed_r17: loss = loss + a.speed_r17 * speed_loss(pred.float(),y,Btr_t[b],SC,ww)
        if a.grad24:
            err = (pred.float()-y)*SC
            gx = err[:,:,1:,:]-err[:,:,:-1,:]
            gy = err[:,1:,:,:]-err[:,:-1,:,:]
            grad = ((gx.square().mul(ww).mean((0,1,2))+1e-8).sqrt() + (gy.square().mul(ww).mean((0,1,2))+1e-8).sqrt())/2
            loss = loss + a.grad24*(grad/REF*VW).mean()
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
        opt.zero_grad()
        if a.pcgrad:
            tl=task_losses(pred.float(),y,ww,SC,REF,a.msloss_r10)
            pc_stats.append(pcgrad(tl,model.parameters()).detach());opt.step()
        else:
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
    if pc_stats:
        co,fr=torch.stack(pc_stats).mean(0).cpu().tolist();print(f'PCGrad ep {ep+1} cosine={co:.5f} conflict={fr:.5f}',flush=True)
    if val.any():
        sc, pv = score(predict(model, LOtr[vi], HHtr[vi], HItr[vi], Btr_t[vi]), Ytr[val])
        if sc > best: best, best_ep = sc, ep + 1
        print(f'ep {ep + 1:02d} · val {sc:.4f} · {pv} · {time.time() - t0:.0f}s', flush=True)
    if swa and ep + 1 >= a.swa_from: swa.update_parameters(model)
    state = dict(args=vars(a), ep=ep+1, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), swa=swa.state_dict(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if dev=='cuda' else None, itr=itr)
    torch.save(state, OUT / 'resume.tmp'); replace_retry(OUT / 'resume.tmp', checkpoint)
    if not val.any(): print(f'ep {ep+1}/{a.epochs} · {time.time()-t0:.0f}s', flush=True)

if swa: model = swa.module                       # pesos promediados: sin mirar val, sirve igual en --full
elif best_state: model.load_state_dict(best_state)  # ponytail: elegir la mejor época con val es optimista
torch.save(model.state_dict(), OUT / 'model.pt')
# lo que el producto necesita para reproducir este modelo con el GFS de Open-Meteo (ver app/modelo.py)
np.savez(OUT / 'stats.npz', mu_x=mu_x, sd_x=sd_x, mu_y=mu_y, sd_y=sd_y, scale=scale, static=S, mu_o=mu_o, sd_o=sd_o, mu_s=mu_s, sd_s=sd_s,
         **base_state, **{k:v for k,v in norm_state.items() if k not in ('mu_x','sd_x')})   # (24,70,35,4): climatología o sesgo por hora
json.dump(vars(a), open(OUT / 'args.json', 'w'))
if a.full:
    pred_test = predict(model, LOte, HHte, HIte, Bte_t)
    assert pred_test.shape == (len(tte),70,35,4) and np.isfinite(pred_test).all()
    np.save(OUT / 'test_pred.npy', pred_test)
    np.save(OUT / 'test_times.npy', tte)

row = dict(name=a.name, args=vars(a), best_val=round(best, 4), best_epoch=best_ep, minutes=round((time.time() - t0) / 60, 1))
if val.any():
    Pv = predict(model, LOtr[vi], HHtr[vi], HItr[vi], Btr_t[vi]); np.save(OUT / 'val_pred.npy', Pv)
    sc, row['per_var_rmse'] = score(Pv, Ytr[val]); row['val'] = round(sc, 6); row['legacy_metric'] = float(1 - (np.sqrt(((Pv-Ytr[val])**2).mean((0,1,2))) / ref).mean()); row['protocol'] = 'legacy' if a.legacy else 'forward'; np.save(OUT / 'val_times.npy', ttr[val])   # score del modelo guardado


row.update(protocol='full', test_hours=len(tte), best_val=None, best_epoch=None)
(OUT / 'result.json').write_text(json.dumps(row, indent=2))
print('RESULTADO', json.dumps(row), flush=True)
(OUT / 'DONE').write_text('ok')
cleanup_checkpoint(checkpoint)
