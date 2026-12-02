"""Prepara una imagen satelital georreferenciada por destino para el relieve 3D."""
import argparse
from contextlib import closing
from io import BytesIO
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image, ImageFilter
from rasterio import band, open as open_raster
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

from extraer_region_senderismo import CRS, DEST, MAX_ZOOM, raster_bounds, world_pixel

WEB = DEST.parent / 'senderismo_web'
TILE_SIZE = 512
WORLD = TILE_SIZE * 2 ** MAX_ZOOM
MAX_TEXTURE = 4096


def sentinel_texture(db, route):
    (south, west), (north, east) = route['bounds']
    # Una franja alrededor de la ruta cubre las laderas visibles al inclinar la cámara.
    x0, y0 = world_pixel(west - .014, north + .014, WORLD)
    x1, y1 = world_pixel(east + .014, south - .014, WORLD)
    left, top, right, bottom = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    image = Image.new('RGB', (right - left, bottom - top))
    for y in range(top // TILE_SIZE, (bottom - 1) // TILE_SIZE + 1):
        for x in range(left // TILE_SIZE, (right - 1) // TILE_SIZE + 1):
            row = db.execute(
                'SELECT data FROM tiles WHERE kind=? AND z=? AND x=? AND y=?',
                ('satelite', MAX_ZOOM, x, y)
            ).fetchone()
            with Image.open(BytesIO(row[0])) as tile:
                image.paste(tile, (x * TILE_SIZE - left, y * TILE_SIZE - top))
    bounds = raster_bounds(*(coordinate / TILE_SIZE for coordinate in (left, top, right, bottom)), MAX_ZOOM)
    return image, bounds


def add_panchromatic_detail(image, bounds, source):
    # Conserva el color de Sentinel-2 y añade el contraste local de la banda de 2 m.
    width, height = (min(MAX_TEXTURE, size * 4) for size in image.size)
    pan = np.zeros((height, width), dtype=np.float32)
    west, south, east, north = bounds
    # El cotejo de bordes en Pastoruri dio un desfase de un píxel Sentinel hacia el este.
    shift = (east - west) / image.width
    with open_raster(source) as raster:
        reproject(
            band(raster, 1), pan, dst_transform=from_bounds(west + shift, south, east + shift, north, width, height),
            dst_crs=CRS, dst_nodata=0, resampling=Resampling.bilinear
        )
    valid = pan > 0
    if not valid.any():
        raise ValueError(f'La escena no cubre la textura: {source}')
    p10, p98 = np.percentile(pan[valid], (10, 98))
    toned = np.clip((pan - p10) * (255 / max(p98 - p10, 1)), 0, 255).astype('uint8')
    smooth = np.asarray(Image.fromarray(toned).filter(ImageFilter.GaussianBlur(2.2)), dtype=np.float32)
    contrast = np.where(valid & (smooth > 12), np.clip((toned - smooth) * .009, -.24, .24), 0)
    rgb = np.asarray(image.resize((width, height), Image.Resampling.BICUBIC), dtype=np.float32)
    # Atenúa el detalle donde el color de Sentinel está saturado por nieve o hielo.
    contrast *= np.clip((255 - rgb.min(axis=2)) / 30, 0, 1)
    return Image.fromarray(np.clip(rgb * (1 + contrast[..., None]), 0, 255).astype('uint8'))


def feather_edges(image):
    width, height = image.size
    x = np.minimum(np.arange(width), np.arange(width)[::-1])
    y = np.minimum(np.arange(height), np.arange(height)[::-1])
    feather = max(1, round(min(width, height) * .06))
    alpha = np.clip(np.minimum(y[:, None], x[None, :]) * (255 / feather), 0, 255).astype('uint8')
    image.putalpha(Image.fromarray(alpha))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pastoruri-pan', type=Path, required=True, help='CBERS_4A_WPM_20250507_245_126_L4_BAND0.tif')
    args = parser.parse_args()
    routes = json.loads((WEB / 'rutas.json').read_text(encoding='utf-8'))
    output = WEB / 'texturas'
    output.mkdir(exist_ok=True)
    textures = {}
    with closing(sqlite3.connect((DEST / 'region.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        for route in routes:
            key = route['id']
            if key != route['areaId']:
                continue
            image, bounds = sentinel_texture(db, route)
            image = image.filter(ImageFilter.UnsharpMask(1.15, 45, 5))
            source = 'Sentinel-2'
            if key == 'pastoruri':
                image = add_panchromatic_detail(image, bounds, args.pastoruri_pan)
                source = 'CBERS_4A_WPM_20250507_245_126_L4'
            feather_edges(image)
            target = output / f'{key}.webp'
            image.save(target, 'WEBP', quality=88, method=6)
            west, south, east, north = transform_bounds(CRS, 'EPSG:4326', *bounds)
            textures[key] = {
                'coordinates': [[west, north], [east, north], [east, south], [west, south]],
                'source': source
            }
            print(f'{key}: {image.width} × {image.height}, {target.stat().st_size / 1024:.0f} KiB', flush=True)
    (output / 'zonas.json').write_text(json.dumps(textures, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
