"""Recorta tres escenas Sentinel-2 del 7 de agosto de 2026 a los mapas de Senda.

Para regenerar estas texturas instala también rasterio en el entorno de Python.
"""
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio import Env, band as read_band, open as open_raster
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

WEB = Path(__file__).resolve().with_name('senderismo_web')
CATALOG = 'https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/'
COGS = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs'
SCENES = [
    ('17/L/RL', 'S2A_17LRL_20260807_0_L2A'),
    ('17/L/RK', 'S2A_17LRK_20260807_0_L2A'),
    ('18/L/TQ', 'S2A_18LTQ_20260807_0_L2A'),
]


def main():
    routes = json.loads((WEB / 'rutas.json').read_text())
    dest = WEB / 'satelite'
    dest.mkdir(exist_ok=True)
    metadata = {}
    with Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_TIMEOUT='30'), ExitStack() as stack:
        sources = [(key, stack.enter_context(open_raster(f'{COGS}/{tile}/2026/8/{key}/TCI.tif')))
                   for tile, key in SCENES]
        for route in routes:
            key = route['areaId']
            if key in metadata:
                continue
            south, west = route['bounds'][0]
            north, east = route['bounds'][1]
            bounds = transform_bounds('EPSG:4326', 'EPSG:3857', west, south, east, north)
            # Misma proyección y extensión que la malla y el mapa topográfico.
            width = 1024
            height = round(width * (bounds[3] - bounds[1]) / (bounds[2] - bounds[0]))
            transform = from_bounds(*bounds, width, height)
            image = np.zeros((3, height, width), dtype=np.uint8)
            used = []
            for scene, src in sources:
                tile = np.zeros_like(image)
                for band in range(3):
                    reproject(
                        source=read_band(src, band + 1), destination=tile[band],
                        dst_transform=transform, dst_crs='EPSG:3857', dst_nodata=0,
                        resampling=Resampling.bilinear,
                    )
                fill = np.any(tile, axis=0) & ~np.any(image, axis=0)
                if fill.any():
                    image[:, fill] = tile[:, fill]
                    used.append(CATALOG + scene)
            coverage = np.any(image, axis=0).mean()
            if coverage < .999:
                raise RuntimeError(f'{key}: cobertura satelital insuficiente ({coverage:.2%}).')
            Image.fromarray(np.moveaxis(image, 0, -1)).save(dest / f'{key}.webp', quality=88)
            metadata[key] = used
            print(f'{key}: {coverage:.2%} de cobertura', flush=True)
    (dest / 'fuentes.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
