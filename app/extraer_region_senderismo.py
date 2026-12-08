"""Genera teselas regionales de Sentinel-2 (10 m) y Copernicus DEM (30 m).

Requiere rasterio y Pillow. La base SQLite contiene teselas XYZ en EPSG:3857.
"""
from contextlib import closing
from io import BytesIO
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image
from rasterio import Env, band, open as open_raster
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

DEST = Path(__file__).resolve().with_name('cartografia_senderismo')
BOUNDS = [-77.96, -10.02, -77.04, -8.87]  # W, S, E, N
MIN_ZOOM, MAX_ZOOM = 7, 13
EXTENT = math.pi * 6378137
CRS = 'EPSG:3857'
DEM_ROOT = 'https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com'
COGS = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs'


def world_pixel(lon, lat, limit):
    return ((lon + 180) / 360 * limit,
            (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * limit)


def tiles(z):
    size = 2 ** z
    west, south, east, north = BOUNDS
    x0, y0 = world_pixel(west, north, size)
    x1, y1 = world_pixel(east, south, size)
    return math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)


def raster_bounds(x0, y0, x1, y1, z):
    step = 2 * EXTENT / 2 ** z
    return (-EXTENT + x0 * step, EXTENT - y1 * step,
            -EXTENT + x1 * step, EXTENT - y0 * step)


def source_urls():
    sat = [
        ('17/L/RL', 'S2A_17LRL_20260807_0_L2A', '2026/8'),
        ('17/L/RK', 'S2A_17LRK_20260807_0_L2A', '2026/8'),
        ('18/L/TQ', 'S2A_18LTQ_20260807_0_L2A', '2026/8'),
        ('18/L/TR', 'S2A_18LTR_20260807_0_L2A', '2026/8'),
        ('17/L/RJ', 'S2B_17LRJ_20260721_0_L2A', '2026/7'),
        ('18/L/TP', 'S2B_18LTP_20260721_0_L2A', '2026/7'),
    ]
    imagery = [f'{COGS}/{tile}/{date}/{key}/TCI.tif' for tile, key, date in sat]
    terrain = []
    for lat in (9, 10, 11):
        dem = f'Copernicus_DSM_COG_10_S{lat:02d}_00_W078_00_DEM'
        terrain.append(f'{DEM_ROOT}/{dem}/{dem}.tif')
    return imagery, terrain


def mosaic(urls, pixels, sat):
    """Compone a la escala más alta, manteniendo la misma cuadrícula para sus padres."""
    tx, ty, rx, by = tiles(MAX_ZOOM)
    # Alinea la cuadrícula a las teselas de mayor detalle.
    width, height = (rx - tx) * pixels, (by - ty) * pixels
    transform = from_bounds(*raster_bounds(tx, ty, rx, by, MAX_ZOOM), width, height)
    shape = ((3, height, width) if sat else (1, height, width))
    dtype, empty = ('uint8', 0) if sat else ('float32', -10000)
    merged = np.full(shape, empty, dtype)
    layer = np.empty_like(merged)
    for url in urls:
        with open_raster(url) as src:
            for i in range(shape[0]):
                reproject(band(src, i + 1), layer[i], dst_transform=transform, dst_crs=CRS,
                          dst_nodata=empty, resampling=Resampling.bilinear, num_threads=3)
        valid = np.any(layer != empty, axis=0) & np.all(merged == empty, axis=0)
        merged[:, valid] = layer[:, valid]
        print(f'{url.split("/")[-2]}: {valid.mean():.1%} adicional', flush=True)
    # Valida dentro de la región efectiva, con los bordes alineados excluidos.
    a, b = world_pixel(BOUNDS[0], BOUNDS[3], 2 ** MAX_ZOOM)
    c, d = world_pixel(BOUNDS[2], BOUNDS[1], 2 ** MAX_ZOOM)
    inner = merged[:, math.ceil((b - ty) * pixels):math.floor((d - ty) * pixels),
                   math.ceil((a - tx) * pixels):math.floor((c - tx) * pixels)]
    missing = np.all(inner == empty, axis=0).mean()
    if missing > .0005:
        raise RuntimeError(f'Faltan datos en {missing:.2%} de la región.')
    if sat:
        rgb = np.moveaxis(merged, 0, -1)
        valid = np.any(rgb, axis=2).astype('uint8') * 255
        image = Image.fromarray(rgb)
        image.putalpha(Image.fromarray(valid))
        return image
    dem = merged[0]
    dem[dem == empty] = 0
    return Image.fromarray(dem)


def encode(tile, sat):
    out = BytesIO()
    if sat:
        tile.save(out, 'WEBP', quality=86, method=2)
    else:
        h = np.asarray(tile).round().astype('int32') + 32768
        rgb = np.stack([h >> 8, h & 255, np.zeros_like(h)], axis=-1).astype('uint8')
        Image.fromarray(rgb).save(out, 'PNG', compress_level=4)
    return out.getvalue()


def pyramid(db, image, pixels, sat):
    x0, y0, x1, y1 = tiles(MAX_ZOOM)
    kind = 'satelite' if sat else 'relieve'
    for z in range(MAX_ZOOM, MIN_ZOOM, -1):
        scale = 2 ** (MAX_ZOOM - z)
        left, top, right, bottom = tiles(z)
        for y in range(top, bottom):
            for x in range(left, right):
                crop = ((x * scale - x0) * pixels, (y * scale - y0) * pixels,
                        ((x + 1) * scale - x0) * pixels, ((y + 1) * scale - y0) * pixels)
                # Recorta primero a tamaño real para evitar asignaciones gigantes en z bajos.
                ox, oy, ex, ey = crop
                box = (max(0, ox), max(0, oy), min((x1 - x0) * pixels, ex), min((y1 - y0) * pixels, ey))
                if box[0] >= box[2] or box[1] >= box[3]:
                    continue
                piece = image.crop(box)
                px0, py0, px1, py1 = (round(value / scale) for value in
                                          (box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy))
                if px0 >= px1 or py0 >= py1:
                    continue
                if scale > 1:
                    piece = piece.resize((px1 - px0, py1 - py0), Image.Resampling.BILINEAR)
                if piece.size != (pixels, pixels):
                    tile = Image.new(image.mode, (pixels, pixels))
                    tile.paste(piece, (px0, py0))
                else:
                    tile = piece
                db.execute('INSERT INTO tiles VALUES (?, ?, ?, ?, ?)', (kind, z, x, y, encode(tile, sat)))
        db.commit()
        print(f'{kind} z{z} · {(right - left) * (bottom - top)} teselas', flush=True)


def overview(db):
    left, top, right, bottom = tiles(MIN_ZOOM)
    for kind, size in [('satelite', 512), ('relieve', 256)]:
        satellite = kind == 'satelite'
        for x in range(left, right):
            for y in range(top, bottom):
                image = Image.new('RGBA' if satellite else 'F', (size, size))
                for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                    row = db.execute('SELECT data FROM tiles WHERE kind=? AND z=? AND x=? AND y=?',
                                     (kind, MIN_ZOOM + 1, x * 2 + dx, y * 2 + dy)).fetchone()
                    if not row:
                        continue
                    piece = Image.open(BytesIO(row[0]))
                    if not satellite:
                        rgb = np.asarray(piece, dtype=np.float32)
                        piece = Image.fromarray(rgb[..., 0] * 256 + rgb[..., 1] - 32768)
                    image.paste(piece.resize((size // 2, size // 2), Image.Resampling.BILINEAR),
                                (dx * size // 2, dy * size // 2))
                db.execute('INSERT INTO tiles VALUES (?, ?, ?, ?, ?)',
                           (kind, MIN_ZOOM, x, y, encode(image, satellite)))
    db.commit()


def main():
    DEST.mkdir(exist_ok=True)
    final = DEST / 'region.sqlite'
    draft = final.with_suffix('.tmp')
    draft.unlink(missing_ok=True)
    imagery, terrain = source_urls()
    with closing(sqlite3.connect(draft)) as db, Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                                                    GDAL_HTTP_TIMEOUT='90', VSI_CACHE='TRUE'):
        db.execute('CREATE TABLE tiles (kind TEXT, z INT, x INT, y INT, data BLOB, PRIMARY KEY (kind,z,x,y)) WITHOUT ROWID')
        db.execute('CREATE TABLE sources (url TEXT PRIMARY KEY) WITHOUT ROWID')
        db.executemany('INSERT INTO sources VALUES (?)', [(url,) for url in imagery + terrain])
        pyramid(db, mosaic(terrain, 256, False), 256, False)
        pyramid(db, mosaic(imagery, 512, True), 512, True)
        overview(db)
    draft.replace(final)
    web = DEST.parent / 'senderismo_web'
    (web / 'region.json').write_text(json.dumps({
        'bounds': BOUNDS, 'minzoom': MIN_ZOOM, 'maxzoom': MAX_ZOOM,
        'offline': list(offline_tiles()), 'sources': imagery + terrain,
    }, ensure_ascii=False, indent=2) + '\n')
    print(f'{final}: {final.stat().st_size / 2**20:.1f} MiB', flush=True)


def offline_tiles():
    for z in range(MIN_ZOOM, 11):
        left, top, right, bottom = tiles(z)
        for x in range(left, right):
            for y in range(top, bottom):
                yield f'teselas/satelite/{z}/{x}/{y}.webp'
                yield f'teselas/relieve/{z}/{x}/{y}.png'


if __name__ == '__main__':
    main()
