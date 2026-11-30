"""Extrae senderos OSM y relieve Terrarium para el mapa local de Senderismo."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from heapq import heappop, heappush
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import requests

WEB = Path(__file__).resolve().with_name('senderismo_web')
OSM = 'https://api.openstreetmap.org/api/0.6/map.json'
TERRAIN = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium'
ZOOM = 14
MESH_SIZE = 160
WORLD = 256 * 2 ** ZOOM
PARK = 'https://visitaareasnaturales.sernanp.gob.pe/anps/parque-nacional-huascaran/'
HEADERS = {'User-Agent': 'BurrosMX-Senderismo/1.0 (+https://github.com/Jimbotz/BurrosMX-Hackathon-IA-PUCP-2026)'}

# Son nodos conectados del sendero, no puntos trazados a mano.
ROUTES = [
    dict(id='laguna69', name='Laguna 69', area='Llanganuco · Cordillera Blanca', difficulty='Exigente',
         origin='Cebollapampa', destination='Orilla de la Laguna 69', minutes=360,
         description='Sube por la quebrada Demanda entre cascadas hasta una laguna al pie del Chacraraju.',
         official=PARK, bbox=(-77.64, -9.066, -77.583, -8.996), ends=(3678225423, 1373659156),
         ways=[62219749, 363655820, 363655821], labels=[62219858, 1373803558, 363655819, 30357663]),
    dict(id='churup', name='Laguna Churup', area='Pitec · Cordillera Blanca', difficulty='Exigente',
         origin='Pitec', destination='Orilla de Churup', minutes=300,
         description='Desde Pitec, un sendero empinado de piedra y escalones llega a la laguna. Hay pasos de roca que requieren atención.',
         official=PARK, bbox=(-77.443, -9.517, -77.380, -9.472), ends=(805874726, 908387289),
         wayName='Sendero directo', wayNote='Incluye escalones y un tramo rocoso exigente, registrado en OpenStreetMap.',
         ways=[1272088646, 1272088647, 1272088648, 77161438, 1272088642, 77161432],
         variants=[dict(id='churup-mirador', wayName='Por el mirador', minutes=325,
                        wayNote='Toma el ramal cartografiado que pasa junto al mirador antes de llegar a la misma orilla.',
                        ways=[1272088646, 1272088647, 1272088648, 77161438, 505291229, 505291230])],
         labels=[3781115101, 136511077, 136511175]),
    dict(id='paron', name='Mirador de Parón', area='Caraz · Cordillera Blanca', difficulty='Moderada',
         origin='Acceso a los miradores', destination='Mirador alto de Parón', minutes=90,
         description='Un ascenso corto y rocoso por el extremo occidental de la laguna, con vistas hacia el fondo del valle.',
         official=PARK, bbox=(-77.703, -9.012, -77.631, -8.968), ends=(1902743617, 12832240402),
         ways=[1231176783], labels=[30357764, 30357776, 12832507022]),
    dict(id='wilcacocha', name='Laguna Wilcacocha', area='Santa Cruz · Cordillera Negra', difficulty='Moderada',
         origin='Puente Santa Cruz', destination='Orilla de Wilcacocha', minutes=240,
         description='Cruza el río Santa y sube por caminos rurales hasta una laguna con vistas a los nevados de la Cordillera Blanca.',
         official='https://consultasenlinea.mincetur.gob.pe/fichaInventario/index.aspx?cod_Ficha=7278',
         wayName='Por el sendero rural', wayNote='Usa tramos de sendero y accesos rurales desde el puente Santa Cruz.',
         bbox=(-77.551, -9.626, -77.495, -9.579), ends=(2503319074, 5663784661), ways=[],
         variants=[dict(id='wilcacocha-camino', wayName='Por el camino de tierra', minutes=270,
                        wayNote='Se desvía por un camino rural sin asfaltar y vuelve a unirse al sendero de la laguna.',
                        avoid=[1271540610])],
         labels=[5733870295, 242886199, 441516208]),
    dict(id='pastoruri', name='Mirador Pastoruri', area='Catac · Cordillera Blanca', difficulty='Exigente',
         origin='Acceso al sendero de Pastoruri', destination='Mirador del glaciar', minutes=150,
         description='El camino de la Ruta del Cambio Climático gana poca distancia horizontal y alcanza más de 5.000 m s. n. m.',
         official=PARK, bbox=(-77.223, -9.933, -77.164, -9.891), ends=(633747313, 5301913850),
         ways=[], labels=[236479894, 5180955422, 236479915]),
]
WALKABLE = {'path', 'footway', 'steps', 'track', 'unclassified', 'residential', 'service', 'tertiary'}


def fetch(url, file):
    if not file.exists():
        response = requests.get(url, headers=HEADERS, timeout=60)
        response.raise_for_status()
        file.write_bytes(response.content)
    return file.read_bytes()


def distance(points):
    lon, lat = np.radians(np.asarray(points).T)
    dlat, dlon = np.diff(lat), np.diff(lon)
    hav = np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
    return 6371008.8 * 2 * np.arcsin(np.sqrt(hav))


def connected_route(ends, nodes, ways, selected):
    graph = defaultdict(list)
    for wid, way in ways.items():
        tags = way.get('tags', {})
        if selected and wid not in selected:
            continue
        if tags.get('highway') not in WALKABLE or tags.get('foot', tags.get('access')) in {'no', 'private'}:
            continue
        ids = way['nodes']
        lengths = distance([nodes[k] for k in ids])
        for a, b, length in zip(ids, ids[1:], lengths):
            graph[a].append((b, length, wid))
            graph[b].append((a, length, wid))
    start, end = ends
    queue, best, previous = [(0, start)], {start: 0}, {}
    while queue:
        cost, node = heappop(queue)
        if node == end:
            path, source = [end], set()
            while node != start:
                node, wid = previous[node]
                path.append(node)
                source.add(wid)
            return [nodes[k] for k in reversed(path)], sorted(source)
        if cost > best[node]:
            continue
        for neighbor, length, wid in graph[node]:
            if cost + length < best.get(neighbor, math.inf):
                best[neighbor] = cost + length
                previous[neighbor] = (node, wid)
                heappush(queue, (best[neighbor], neighbor))
    raise ValueError(f'Los nodos OSM {start} y {end} no están conectados.')


def mercator(lon, lat):
    return ((np.asarray(lon) + 180) / 360 * WORLD,
            (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * WORLD)


def unproject(x, y):
    return x / WORLD * 360 - 180, float(np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * y / WORLD)))))


def extent(track):
    lon, lat = np.array(track).T
    x, y = mercator(lon, lat)
    height = max(400, max(np.ptp(x), np.ptp(y)) * 1.8)
    width = height * 1.4
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    return math.floor(cx - width / 2), math.floor(cy - height / 2), math.ceil(cx + width / 2), math.ceil(cy + height / 2)


def relief(bounds, cache):
    left, top, right, bottom = bounds
    coords = [(x, y) for y in range(top // 256, (bottom - 1) // 256 + 1)
              for x in range(left // 256, (right - 1) // 256 + 1)]

    def load(xy):
        x, y = xy
        raw = fetch(f'{TERRAIN}/{ZOOM}/{x}/{y}.png', cache / f'{ZOOM}-{x}-{y}.png')
        rgb = np.asarray(Image.open(BytesIO(raw)).convert('RGB'), dtype=np.float32)
        return (x, y), rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768

    x0, y0 = coords[0]
    x1, y1 = coords[-1]
    mosaic = np.empty(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (x, y), tile in pool.map(load, coords):
            i, j = (y - y0) * 256, (x - x0) * 256
            mosaic[i:i + 256, j:j + 256] = tile
    return mosaic[top - y0 * 256:bottom - y0 * 256, left - x0 * 256:right - x0 * 256]


def elevation_profile(track, dem, bounds):
    cumulative = np.r_[0, np.cumsum(distance(track))]
    samples = np.linspace(0, cumulative[-1], math.ceil(cumulative[-1] / 30) + 1)
    lon, lat = (np.interp(samples, cumulative, co) for co in np.array(track).T)
    x, y = mercator(lon, lat)
    x, y = x - bounds[0] - 0.5, y - bounds[1] - 0.5
    ix, iy = x.astype(int), y.astype(int)
    fx, fy = x - ix, y - iy
    z = ((dem[iy, ix] * (1 - fx) + dem[iy, ix + 1] * fx) * (1 - fy) +
         (dem[iy + 1, ix] * (1 - fx) + dem[iy + 1, ix + 1] * fx) * fy)
    smooth = np.convolve(np.pad(z, 1, mode='edge'), [.25, .5, .25], mode='valid')
    trace = [[round(float(a), 6), round(float(b), 6), int(round(c)), int(round(d))]
             for a, b, c, d in zip(lon, lat, smooth, samples)]
    # El regreso por el mismo trazado convierte las bajadas de ida en subidas.
    gain = round(float(np.abs(np.diff(smooth)).sum()) / 5) * 5
    return trace, round(float(cumulative[-1]) * 2 / 1000, 1), gain, round(float(max(smooth)))


def render_map(dem, bounds, nodes, ways, labels, node_labels, file):
    # Relieve hipsométrico suave, sombreado desde el noroeste y curvas cada 100 m.
    dy, dx = np.gradient(dem)
    light = np.clip((dx + dy) / np.sqrt(280 + dx ** 2 + dy ** 2), -1, 1)
    stops = [2500, 3300, 4150, 4900, 6100]
    colors = [[188, 206, 168], [205, 217, 177], [218, 220, 190], [229, 222, 201], [245, 243, 233]]
    rgb = np.stack([np.interp(dem, stops, col) for col in np.array(colors).T], axis=-1)
    rgb += 30 * light[..., None]
    band = np.floor(dem / 100)
    lines = np.zeros(dem.shape, dtype=bool)
    lines[1:] |= np.diff(band, axis=0) != 0
    lines[:, 1:] |= np.diff(band, axis=1) != 0
    rgb[lines] *= 0.90
    im = Image.fromarray(rgb.clip(0, 255).astype('uint8'))
    zoom = 1024 / max(im.size)
    im = im.resize(tuple(round(d * zoom) for d in im.size), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(im)

    def pixel(points):
        xx, yy = mercator(*np.array(points).T)
        return list(zip((xx - bounds[0]) * zoom, (yy - bounds[1]) * zoom))

    projected = {wid: pixel([nodes[k] for k in w['nodes']]) for wid, w in ways.items()}
    for wid, w in ways.items():
        t, xy = w.get('tags', {}), projected[wid]
        if t.get('natural') in {'water', 'glacier'} and w['nodes'][0] == w['nodes'][-1]:
            fill = '#85bcc7' if t['natural'] == 'water' else '#e3eeeb'
            draw.polygon(xy, fill=fill, outline='#7ba5a9')
        elif t.get('waterway') in {'river', 'stream'}:
            draw.line(xy, fill='#83b0b9', width=2)
    for wid, w in ways.items():
        h, xy = w.get('tags', {}).get('highway'), projected[wid]
        if h in WALKABLE:
            draw.line(xy, fill='#f3edda' if h in {'path', 'footway', 'steps'} else '#fcf8e5',
                      width=2 if h in {'path', 'footway', 'steps'} else 4)
    font = ImageFont.load_default(19)
    for key in labels:
        label = node_labels.get(key) or ways[key]['tags']['name']
        if key in nodes:
            x, y = pixel([nodes[key]])[0]
        else:
            xy = np.array(projected[key])
            x, y = xy.mean(axis=0)
        draw.text((x, y), label, anchor='mm', font=font, fill='#293f3a', stroke_width=2, stroke_fill='#f4f1de')
    im.save(file, quality=88)


def extract(config, cache):
    route = config.copy()
    bbox, ends, selected, labels = (route.pop(key) for key in ('bbox', 'ends', 'ways', 'labels'))
    variants = route.pop('variants', [])
    url = f"{OSM}?bbox={','.join(map(str, bbox))}"
    data = json.loads(fetch(url, cache / f"{route['id']}.json"))
    nodes = {n['id']: (n['lon'], n['lat']) for n in data['elements'] if n['type'] == 'node'}
    ways = {w['id']: w for w in data['elements'] if w['type'] == 'way'}
    names = {n['id']: n['tags']['name'] for n in data['elements'] if n['type'] == 'node' and n.get('tags', {}).get('name')}
    paths = [(route, *connected_route(ends, nodes, ways, selected))]
    for variant in variants:
        info = route | variant
        avoid = info.pop('avoid', [])
        allowed = {wid: way for wid, way in ways.items() if wid not in avoid}
        paths.append((info, *connected_route(ends, nodes, allowed, info.pop('ways', []))))
    bounds = extent([point for _, track, _ in paths for point in track])
    dem = relief(bounds, cache)
    west, north = unproject(bounds[0], bounds[1])
    east, south = unproject(bounds[2], bounds[3])
    for info, track, source_ids in paths:
        profile, km, gain, high = elevation_profile(track, dem, bounds)
        info.update(track=[[round(x, 6), round(y, 6)] for x, y in track], profile=profile,
                    areaId=route['id'], bounds=[[south, west], [north, east]], distance=km,
                    ascent=gain, highest=high, osmWays=source_ids, osmExtract=url)
        print(f"{info['id']}: {km} km, +{gain} m, {high} m s. n. m.", flush=True)
    render_map(dem, bounds, nodes, ways, labels, names, WEB / 'mapas' / f"{route['id']}.webp")
    terrain = Image.fromarray(dem).resize((MESH_SIZE, MESH_SIZE), Image.Resampling.BILINEAR)
    np.rint(np.asarray(terrain)).astype('<i2').tofile(WEB / 'relieve' / f"{route['id']}.bin")
    return [info for info, _, _ in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    (WEB / 'mapas').mkdir(parents=True, exist_ok=True)
    (WEB / 'relieve').mkdir(parents=True, exist_ok=True)
    routes = [info for route in ROUTES for info in extract(route, args.cache_dir)]
    (WEB / 'rutas.json').write_text(json.dumps(routes, ensure_ascii=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
