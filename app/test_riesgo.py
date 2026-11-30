"""python app/test_riesgo.py · FFWI, estados/ventanas de quema y orientación de la grilla."""
from pathlib import Path

import numpy as np

import riesgo as R

# FFWI: valores de control
for t_f, rh, mph, esperado in [(70, 30, 10, 21.97), (70, 30, 0, 2.186), (86, 15, 20, 53.0), (50, 80, 5, 4.54)]:
    assert abs(R.ffwi(t_f, rh, mph) - esperado) < 0.05, (t_f, rh, mph, R.ffwi(t_f, rh, mph))
assert R.ffwi(120, 1, 200) == 100 and R.categoria(np.array([10, 20, 49, 50])).tolist() == [0, 1, 2, 3]

# Ventanas: 12 horas desde las 6 h, viento suave, húmedo y fresco
hora, n = np.arange(6, 18), 12
v, rh, t = np.full(n, 2.0), np.full(n, 60.0), np.full(n, 15.0)
f = R.ffwi(t * 9 / 5 + 32, rh, v * 2.23694)
no_baja = np.zeros(n, bool)

est, _ = R.estados(v, rh, t, f, hora, no_baja)                     # 1) caso seguro: todo el día
assert R.ventanas(est) == [(0, 11)] and est[11] == R.PRECAUCION, est    # 17 h ya está fuera del horario
assert R.resumen_dia(hora.tolist(), est.tolist(), [[]] * n)['semaforo'] == 'verde'

v2 = v.copy(); v2[8] = 9.0                                         # 2) viento fuerte a las 14 h
est, mot = R.estados(v2, rh, t, f, hora, no_baja)
assert est[4] == R.NO and mot[4] == ['pronto'], (est, mot[4])      # 4 h antes ya es "no quemar"
assert R.ventanas(est) == [(0, 2), (9, 11)], R.ventanas(est)       # 6–8 h y, pasado el viento, 15–17 h
r = R.resumen_dia(hora.tolist(), est.tolist(), mot)
assert r['semaforo'] == 'verde' and r['ventanas'] == [[6, 8], [15, 17]] and r['bloqueos'] == [[8, 15, ['pronto', 'viento']]], r
assert r['texto'] == 'seguro 6–8 h; no quemar 8–15 h (empeora en < 6 h, viento fuerte); seguro 15–17 h', r['texto']

est, mot = R.estados(v, rh, t, f, hora, np.ones(n, bool))           # 3) confianza baja: segura -> precaución
assert (est == R.PRECAUCION).all() and not R.ventanas(est) and mot[0] == ['confianza']
assert R.resumen_dia(hora.tolist(), est.tolist(), mot)['razones'] == ['confianza']

# Orientación: fila 0 = sur. Huaraz (~3,050 m) y el Huascarán (6,768 m) caen en celdas con esa altura
st = np.load(Path(__file__).resolve().parents[1] / 'data' / 'static.npz')
i, j = R.celda(-9.527, -77.528, st['wrf_lats'], st['wrf_lons'])
assert abs(st['wrf_lats'][i] + 9.527) < 0.014 and abs(st['wrf_lons'][j] + 77.528) < 0.014 and 2700 < st['dem'][i, j] < 3600
assert st['dem'][R.celda(-9.122, -77.604, st['wrf_lats'], st['wrf_lons'])] > 5000
assert R.celda(-12.0, -77.0, st['wrf_lats'], st['wrf_lons']) is None   # Lima: fuera del dominio

assert R.flecha([10, 20, 30]) == '↑' and R.flecha([30, 29, 28]) == '→'
print('test_riesgo: OK')
