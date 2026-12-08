"""Calcula por carretera los tramos de «Cómo llegar» (acceso.json) y los guarda en caminos.json.

Cada tramo de ida va desde el paradero de la opción (o la Plaza de Armas de Huaraz si la agencia te recoge)
hasta el siguiente punto: la parada intermedia del tramo ("hasta") o el inicio A del sendero (rutas.json).
Se calcula una sola vez y la app lo lee sin conexión; el GPS compara tu posición con estos trazados.

Uso: python app/extraer_caminos_acceso.py
"""
import json
import math
import time
import urllib.request
from datetime import date
from pathlib import Path

WEB = Path(__file__).resolve().with_name('senderismo_web')
HUARAZ = [-9.52999, -77.52894]  # Plaza de Armas de Huaraz (OSM, relación 5646788)
# Perfil "trocha": la vía AN-810 a Pastoruri no es ruteable para autos en OSM; el perfil peatonal sí sigue la trocha.
SERVERS = {
    'auto': 'https://router.project-osrm.org/route/v1/driving/',
    'pie': 'https://routing.openstreetmap.de/routed-foot/route/v1/driving/',
    'trocha': 'https://routing.openstreetmap.de/routed-foot/route/v1/driving/',
}
HEADERS = {'User-Agent': 'BurrosMX-Senderismo/1.0 (+https://github.com/Jimbotz/BurrosMX-Hackathon-IA-PUCP-2026)'}
TOLERANCE_M = 12


def osrm(profile, a, b):
    url = f"{SERVERS[profile]}{a[1]},{a[0]};{b[1]},{b[0]}?overview=full&geometries=geojson"
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as response:
        route = json.load(response)['routes'][0]
    time.sleep(1)  # servidores públicos: una consulta por segundo
    return route['geometry']['coordinates']


def metres(a, b):
    lat = math.radians((a[1] + b[1]) / 2)
    return math.hypot((b[0] - a[0]) * math.cos(lat), b[1] - a[1]) * 111_195


def simplify(points, tolerance=TOLERANCE_M):
    """Douglas–Peucker en proyección local: quita vértices que se desvían menos de `tolerance` metros."""
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    kx = math.cos(math.radians(a[1])) * 111_195
    ax, ay, bx, by = a[0] * kx, a[1] * 111_195, b[0] * kx, b[1] * 111_195
    length = math.hypot(bx - ax, by - ay) or 1
    far, index = 0, 0
    for i, p in enumerate(points[1:-1], 1):
        d = abs((bx - ax) * (ay - p[1] * 111_195) - (ax - p[0] * kx) * (by - ay)) / length
        if d > far:
            far, index = d, i
    if far <= tolerance:
        return [a, b]
    return simplify(points[:index + 1], tolerance)[:-1] + simplify(points[index:], tolerance)


def main():
    access = json.loads((WEB / 'acceso.json').read_text(encoding='utf-8'))
    routes = {r['id']: r for r in json.loads((WEB / 'rutas.json').read_text(encoding='utf-8'))}
    out = {'generado': date.today().isoformat(),
           'fuente': 'OSRM sobre OpenStreetMap (router.project-osrm.org y routing.openstreetmap.de), © colaboradores de OSM',
           'rutas': {}}
    for area, info in access['rutas'].items():
        if info['estado'] == 'cerrada':
            continue
        start_a = [routes[area]['track'][0][1], routes[area]['track'][0][0]]
        options = []
        for option in info['opciones']:
            here = HUARAZ if option.get('recojo') or 'punto' not in option else option['punto']
            legs = []
            for index, leg in enumerate(option['ida']):
                end = start_a if index == len(option['ida']) - 1 else leg['hasta']
                stops = [here, *leg.get('por', []), end]
                profiles = leg.get('perfiles') or ['pie' if leg['modo'] == 'pie' else 'auto'] * (len(stops) - 1)
                line = []
                for (a, b), profile in zip(zip(stops, stops[1:]), profiles):
                    line += osrm(profile, a, b)[1 if line else 0:]
                # OSRM empieza y termina en la vía más cercana; se unen el paradero y el inicio A exactos.
                first, last = [here[1], here[0]], [end[1], end[0]]
                line = ([first] if metres(first, line[0]) > 5 else []) + line + ([last] if metres(line[-1], last) > 5 else [])
                line = simplify([[round(x, 5), round(y, 5)] for x, y in line])
                legs.append({'metros': round(sum(metres(p, q) for p, q in zip(line, line[1:]))), 'coords': line})
                print(f'{area} · {option["nombre"]} · {leg["a"]}: {legs[-1]["metros"] / 1000:.1f} km, {len(line)} puntos')
                here = end
            options.append(legs)
        out['rutas'][area] = options
    (WEB / 'caminos.json').write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
