# AndesGuard AI en un contenedor: la web, las APIs y el modelo R13 en CPU, en un solo proceso (app/senderismo.py).
# Los datos oficiales de Kaggle (data/static.npz y data/test.npz) NO entran en la imagen: se montan al ejecutarla.
# Uso y despliegue con HTTPS: docs/WEATHER_DEPLOYMENT.md, sección «Docker».
FROM python:3.13-slim

WORKDIR /srv/andesguard
# LightGBM (miembros R17 de INIT53) necesita OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-weather.lock.txt .
RUN pip install --no-cache-dir -r requirements-weather.lock.txt

# Lo que no hace falta para servir (entrenamiento, Android, datos, pruebas) lo deja fuera .dockerignore.
COPY . .

RUN useradd --system --home /srv/andesguard andesguard \
    && mkdir -p /var/cache/andesguard-weather && chown andesguard /var/cache/andesguard-weather
USER andesguard

ENV PORT=8000 \
    ANDESGUARD_DATA_DIR=/srv/andesguard/data \
    ANDESGUARD_CACHE_DIR=/var/cache/andesguard-weather \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=10s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/meteo/status', timeout=8)"
CMD ["python", "app/senderismo.py"]
