"""QuemaSegura · derivados, índices de incendio, estado por hora y ventanas de quema. Funciones puras (numpy).

Entrada: salida del modelo (..., 4) = RH (%), T (K), U, V (m/s). Pruebas: python app/test_riesgo.py
"""
from collections import Counter

import numpy as np

# ponytail: umbrales PRELIMINARES. Validar con SERFOR / bomberos forestales antes de presentarlos como recomendación.
CONFIG = dict(
    no_viento=6.0, no_rh=30.0, no_ffwi=50.0,         # no quemar ahora
    fut_viento=8.0, fut_rh=25.0, fut_h=6,            # no quemar si esto pasa en las 6 h siguientes (el fuego sigue vivo)
    ok_hora=(6, 17), ok_viento=(1.0, 4.0), ok_rh=40.0, ok_t=22.0, ok_ffwi=30.0,   # segura (hora de Lima, [6, 17))
    min_ventana_h=2,
    categorias=(20, 35, 50),                         # FFWI: bajo < 20 ≤ moderado < 35 ≤ alto < 50 ≤ extremo
    conf_den=(25.36, 2.6776, 2.0876),                # denominadores de la métrica: RH, U, V
    conf_terciles=(0.1169, 0.1633),                  # desacuerdo 3×3 en las localidades, julio 2024 (quema_segura.py --calibrar)
    tendencia_tol=3.0,                               # FFWI: cambio menor a esto = estable
)
SEGURA, PRECAUCION, NO = 0, 1, 2
ESTADOS = ('Segura', 'Precaución', 'No quemar')
CATEGORIAS = ('bajo', 'moderado', 'alto', 'extremo')
CONFIANZA = ('alta', 'media', 'baja')


def ffwi(t_f, rh, mph):
    """Fosberg Fire Weather Index (T en °F, RH en %, viento en mph), acotado a 0–100."""
    t_f, rh, mph = (np.asarray(a, float) for a in (t_f, rh, mph))
    m = np.select([rh < 10, rh < 50],
                  [0.03229 + 0.281073 * rh - 0.000578 * rh * t_f, 2.22749 + 0.160107 * rh - 0.01478 * t_f],
                  21.0606 + 0.005565 * rh ** 2 - 0.00035 * rh * t_f - 0.483199 * rh)
    x = m / 30
    return np.clip((1 - 2 * x + 1.5 * x ** 2 - 0.5 * x ** 3) * np.sqrt(1 + mph ** 2) / 0.3002, 0, 100)


def derivados(P):
    """(..., 4) -> dict: rh %, t °C, viento m/s, dir (de donde viene, °), rocio °C, vpd hPa, ffwi, hdw."""
    P = np.asarray(P, float)
    rh, t, u, v = P[..., 0].clip(0.1, 100), P[..., 1] - 273.15, P[..., 2], P[..., 3]
    vel, g = np.hypot(u, v), 17.625 * t / (t + 243.04)
    d = dict(rh=rh, t=t, viento=vel, dir=(np.degrees(np.arctan2(-u, -v)) + 360) % 360)
    d['rocio'] = 243.04 * (np.log(rh / 100) + g) / (17.625 - np.log(rh / 100) - g)   # Magnus
    d['vpd'] = 6.1094 * np.exp(g) * (1 - rh / 100)
    d['ffwi'] = ffwi(t * 9 / 5 + 32, rh, vel * 2.23694)
    d['hdw'] = d['vpd'] * vel      # ponytail: Hot-Dry-Windy de superficie (el original usa la capa baja); secundario
    return d


def categoria(f, c=CONFIG): return np.digitize(f, c['categorias'])          # 0 bajo … 3 extremo


def desacuerdo(sd, c=CONFIG):
    """Desviación del ensamble (..., 4) -> desacuerdo normalizado en RH, U, V (como la métrica)."""
    sd = np.asarray(sd, float); a, b, d = c['conf_den']
    return (sd[..., 0] / a + sd[..., 2] / b + sd[..., 3] / d) / 3


def confianza(d, c=CONFIG): return np.digitize(d, c['conf_terciles'])        # 0 alta, 1 media, 2 baja


MOTIVOS = dict(viento='Viento fuerte', seco='Aire seco', extremo='Riesgo extremo', pronto='Empeora en < 6 h',
               horario='Fuera de horario', calma='Sin viento', viento_mod='Viento moderado', humedad='Humedad baja',
               calor='Calor', moderado='Riesgo moderado', confianza='Confianza baja')


def estados(viento, rh, t, ffwi_, hora, conf_baja, c=CONFIG):
    """Serie horaria de UNA localidad -> (estado por hora, códigos de motivo por hora; ver MOTIVOS). hora = Lima."""
    v, rh, t, f = (np.asarray(a, float) for a in (viento, rh, t, ffwi_))
    ahora_no = (v >= c['no_viento']) | (rh < c['no_rh']) | (f >= c['no_ffwi'])
    critico = (v >= c['fut_viento']) | (rh < c['fut_rh'])
    est, mot = [], []
    for h in range(len(v)):
        fut = slice(h + 1, h + 1 + c['fut_h'])
        m = [k for k, si in (('viento', v[h] >= c['no_viento']), ('seco', rh[h] < c['no_rh']),
                             ('extremo', f[h] >= c['no_ffwi']), ('pronto', critico[fut].any())) if si]
        if m:
            est.append(NO); mot.append(m); continue
        m = [k for k, si in (('horario', not c['ok_hora'][0] <= hora[h] < c['ok_hora'][1]), ('calma', v[h] < c['ok_viento'][0]),
                             ('viento_mod', v[h] > c['ok_viento'][1]), ('humedad', rh[h] < c['ok_rh']), ('calor', t[h] > c['ok_t']),
                             ('moderado', f[h] >= c['ok_ffwi']), ('pronto', ahora_no[fut].any())) if si]
        if not m and conf_baja[h]: m = ['confianza']
        est.append(PRECAUCION if m else SEGURA); mot.append(m)
    return np.array(est), mot


def tramos(est, valor, min_h=1):
    """Índices [ini, fin) de tramos seguidos con est == valor y largo ≥ min_h."""
    out, i0 = [], None
    for i, e in enumerate(list(est) + [None]):
        if e == valor and i0 is None: i0 = i
        elif e != valor and i0 is not None:
            if i - i0 >= min_h: out.append((i0, i))
            i0 = None
    return out


def ventanas(est, c=CONFIG): return tramos(est, SEGURA, c['min_ventana_h'])


def resumen_dia(hora, est, mot, c=CONFIG):
    """Un día de una localidad -> dict(semaforo, ventanas [[h0, h1]], bloqueos [[h0, h1, códigos]], razones, texto).
    Semáforo: verde (hay ventana), rojo (todo el horario es 'no quemar'), amarillo (resto) o None si ya no quedan
    horas de quema en el día. razones: los 3 motivos más frecuentes en el horario de quema."""
    dia = [i for i, h in enumerate(hora) if c['ok_hora'][0] <= h < c['ok_hora'][1]]
    if not dia: return dict(semaforo=None, ventanas=[], bloqueos=[], razones=[], texto='ya pasó el horario de quema')
    ven = [[hora[a], hora[b - 1] + 1] for a, b in ventanas(est, c)]
    blo = []
    for a, b in tramos([est[i] for i in dia], NO):
        a, b = dia[a], dia[b - 1]
        blo.append([hora[a], hora[b] + 1, list(dict.fromkeys(k for i in range(a, b + 1) for k in mot[i]))])
    cuenta = Counter(k for i in dia if est[i] != SEGURA for k in mot[i] if k != 'horario')
    sem = 'verde' if ven else 'rojo' if all(est[i] == NO for i in dia) else 'amarillo'
    partes = sorted([(a, f'seguro {a}–{b} h') for a, b in ven] +
                    [(a, f'no quemar {a}–{b} h ({", ".join(MOTIVOS[k].lower() for k in ks)})') for a, b, ks in blo])
    return dict(semaforo=sem, ventanas=ven, bloqueos=blo, razones=[k for k, _ in cuenta.most_common(3)],
                texto='; '.join(p for _, p in partes) or 'sin ventana segura')


def flecha(serie, c=CONFIG):
    """Tendencia del FFWI máximo diario: ↑ sube, ↓ baja, → estable (último día contra el primero)."""
    d = serie[-1] - serie[0]
    return '↑' if d > c['tendencia_tol'] else '↓' if d < -c['tendencia_tol'] else '→'


def celda(lat, lon, lats, lons):
    """Celda (i, j) más cercana en la grilla de 3 km (fila 0 = sur) o None si el punto cae fuera del dominio."""
    paso = abs(lats[1] - lats[0]) / 2
    if not (lats.min() - paso <= lat <= lats.max() + paso and lons.min() - paso <= lon <= lons.max() + paso): return None
    return int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())
