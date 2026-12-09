# Despliegue del servicio meteorológico (fase 7A)

Guía breve para poner en marcha el servicio de AndesGuard AI. El detalle está en los documentos enlazados:

- [WEATHER_API.md](WEATHER_API.md): contratos y errores;
- [INFERENCE.md](INFERENCE.md): modelo, datos y entorno;
- [MODEL_INTEGRATION.md](MODEL_INTEGRATION.md): registro, activación y modelo final;
- [WEATHER_BENCHMARKS.md](WEATHER_BENCHMARKS.md): rendimiento y carga.

El modelo activo es el **R13 compacto (provisional)**, `r13-796695d7915f`. El modelo definitivo del equipo **todavía no está establecido**.

## 1. Instalación

Python 3.12 o 3.13, solo CPU:

```bash
python3 -m venv .venv-weather
```

```bash
.venv-weather/bin/pip install -r requirements-weather.lock.txt
```

El lock fija torch CPU (≥ 2.6, `weights_only`), numpy, pandas y requests (ver INFERENCE.md, sección de entorno). El script de arranque no instala nada.

## 2. Datos y artefactos

| Archivo | Obligatorio | Origen |
|---|---|---|
| `data/static.npz` | Sí | Dataset oficial de la competencia, no versionado (INFERENCE.md) |
| `data/test.npz` | Solo para el modo histórico | Dataset oficial, no versionado |
| `models/senderismo/*` (7 checkpoints del R13) | Sí | Versionados en el repositorio (34 MB) |
| `models/registry.json` + `models/validaciones/r13-796695d7915f.json` | Sí | Versionados; la activación exige el informe operativo enlazado (MODEL_INTEGRATION.md §13.6) |

## 3. Variables de entorno

Partir de [`deploy/weather.env.example`](../deploy/weather.env.example) (sin credenciales; Open-Meteo no usa clave):

```bash
cp deploy/weather.env.example deploy/weather.env
```

No versiones `deploy/weather.env`. Las variables principales son:

- `PORT`;
- `ANDESGUARD_DATA_DIR`, `ANDESGUARD_MODEL_REGISTRY` y `ANDESGUARD_CACHE_DIR`;
- `ANDESGUARD_MODEL` y `ANDESGUARD_MODEL_FALLBACK`, que no saltan la política de activación;
- `ANDESGUARD_TORCH_THREADS`;
- los límites de solicitudes y las opciones de Open-Meteo.

La lista completa con sus valores por defecto está en `app/weather/config.py` y WEATHER_API.md.

## 4. Arranque

Para comprobar Python, torch ≥ 2.6, datos, registro y modelo autorizado, sin cargar pesos:

```bash
deploy/start_weather.sh --check
```

Para comprobar y arrancar `app/senderismo.py`:

```bash
deploy/start_weather.sh
```

Con `PYTHON=/ruta/python` se elige el intérprete y con `ENV_FILE=...` otro archivo de configuración. Si falta un requisito, el script se detiene sin arrancar.

El servidor escucha en `0.0.0.0:$PORT`. No hay cambio de modelo en caliente: tras `weather.activar` hay que reiniciar.

## 5. Estado

```bash
curl -s http://127.0.0.1:8000/api/meteo/status
```

El status no descarga ni infiere. Muestra `model.id`, `model_version`, `status: provisional`, `loaded` y `fallback`.

`status: degraded` es normal hasta que haya GFS vivo guardado: el modelo funciona, pero falta la descarga en vivo. Ver WEATHER_API.md para el significado de cada estado.

## 6. Precalentamiento

La primera predicción carga el modelo y hace una inferencia de bloque. En este contenedor (4 vCPU) tarda unos 11 s; las siguientes salen de la caché en unos 10 ms.

Para precalentar, haz una solicitud por modo antes de la demo:

```bash
curl -s -X POST http://127.0.0.1:8000/api/meteo/puntos -H 'Content-Type: application/json' \
  -d '{"mode":"historico","start_time":"2024-07-15T05:00:00Z","forecast_hours":6,"points":[{"id":"huaraz","latitude":-9.53,"longitude":-77.53}]}'
```

En vivo, la misma solicitud con `"mode":"vivo"` y sin `start_time` descarga el GFS una vez y lo guarda en la caché.

## 7. Ejemplos

**Histórico** (GFS oficial de `test.npz`, julio de 2024; **no es un pronóstico actual**):

```bash
curl -s 'http://127.0.0.1:8000/api/meteo/grid?mode=historico&source=ia&variable=temperature_c&time=2024-07-15T08:00:00Z'
```

```bash
curl -s 'http://127.0.0.1:8000/api/pronostico/laguna69?modo=historico'
```

**En vivo** (necesita salida a `api.open-meteo.com`):

```bash
curl -s 'http://127.0.0.1:8000/api/pronostico/laguna69?modo=vivo'
```

Para `POST /api/meteo/sectores` y los demás campos, ver WEATHER_API.md.

## 8. Pendiente antes de exponerlo públicamente

- **CORS.** El servidor no envía cabeceras `Access-Control-*`, así que solo funciona en el mismo origen: el frontend lo sirve el mismo proceso. Si el frontend se aloja aparte, hay que decidir los orígenes permitidos (en el proxy inverso o en el servidor).
- **TLS.** El servidor es HTTP plano (librería estándar). Hay que ponerlo detrás de un proxy inverso con HTTPS (nginx, Caddy o el balanceador del proveedor) y no exponer el puerto directamente.
- **Alojamiento.** Está por decidir. Requisitos orientativos:
  - unos 1,5 GB de RAM: el pico observado fue de 0,8 GB de RSS en el ensayo 6C;
  - 2–4 vCPU;
  - disco para la caché (512 MB por defecto) y para `data/`;
  - salida a `api.open-meteo.com` para el modo vivo.

  Para varios workers, ver la sección de carga en WEATHER_BENCHMARKS.md.

## 9. Integración con Senda (senderismo) y SAR

- **Senda:** usa `GET /api/pronostico/{ruta}?modo=vivo|historico`. El contrato no cambió; `meta` añade `modeloId` y `modeloVersion`.
- **SAR:** consume `GET /api/meteo/grid` con el contrato de `weather-grid.mjs` (rama `feature/sar-relevo`), y `POST /api/meteo/sectores` y `/puntos` según WEATHER_API.md.
- **Un solo modelo:** Senda, SAR, QuemaSegura y `/api/meteo/*` usan el mismo servicio y el mismo modelo activo. Cada respuesta indica su `model_version`.

## 10. Incorporar el modelo definitivo (resumen)

El procedimiento completo está en MODEL_INTEGRATION.md §11 y la lista de comprobación en §13.11.

1. Recibir los artefactos reales y sus sha256 por un canal autorizado: mismos pesos que la submission final.
2. Traer el código de inferencia sin fusionar ramas.
3. Escribir el manifiesto a partir de `models/templates/` y registrarlo con `permitida: false`.
4. Ejecutar `python -m weather.validar_modelo <id>` y después `--inferencia --salida`.
5. Copiar el informe sin modificarlo a `models/validaciones/<model_version>.json`.
6. Autorizar (decisión humana) con `permitida`, `model_version_validada` e `informe_operativo`.
7. Ensayarlo en un registro temporal con `app/tests/weather/ensayo_sustitucion.py`, adaptado al nuevo id.
8. Ejecutar `weather.activar <id>`, reiniciar y verificar. Si algo falla, `--revertir`.

## 11. Checklist previo a la demostración

- [ ] `deploy/start_weather.sh --check` sin fallos y modelo `r13` autorizado.
- [ ] `/api/meteo/status`: `model_version = r13-796695d7915f`, `fallback.used = false`.
- [ ] Precalentado: una solicitud histórica y, si hay red, una en vivo.
- [ ] La interfaz rotula el modo histórico como datos de julio de 2024, no como pronóstico actual.
- [ ] Se anuncia el R13 compacto como modelo **provisional**, sin métricas propias (las cifras de LB son del R13 de 36 miembros; ver MODEL_AUDIT.md).
- [ ] Caché en un disco persistente (`ANDESGUARD_CACHE_DIR`) y espacio libre.
- [ ] Proxy HTTPS y CORS resueltos si la demo es pública.
- [ ] Senda (`/api/pronostico/laguna69`) y SAR (`/api/meteo/grid`) probados contra el mismo servidor.

## 12. Docker

El `Dockerfile` de la raíz arma una imagen con la web, las APIs, la cartografía y los modelos (R13 e INIT53). Pesa unos 2 GB, casi todo torch CPU. Los datos oficiales no entran en la imagen: `data/` se monta al ejecutarla, así la imagen se puede compartir sin publicar los archivos de Kaggle. `services/config.mjs` (Supabase) sí entra: no está en git, pero solo lleva la clave pública `anon`, protegida por RLS.

Probada el 8 de diciembre de 2026 en arm64 con Docker 29: la web, las teselas, `/api/pronostico` en vivo (23 s la primera vez) e histórico, `/api/meteo/grid` del modelo, del GFS y de INIT53. Pico de RAM: unos 550 MB. Por eso no alcanzan los planes gratuitos de 512 MB.

Para probarla en local:

```bash
docker build -t andesguard .
docker run -p 8000:8000 -v "$PWD/data:/srv/andesguard/data:ro" \
  $(for d in fusion41 r17 r30 data01_data03; do echo -v "$PWD/models/$d:/srv/andesguard/models/$d:ro"; done) \
  -v "$PWD/model_assets:/srv/andesguard/model_assets:ro" \
  -v "$PWD/data/static.npz:/srv/andesguard/train/reproducibility/correctores/static.npz:ro" andesguard
```

**INIT53 (modelo activo):** sus pesos (2,2 GB), sus activos (`model_assets/`, derivados de `train.npz`) y el `static.npz` que leen los correctores tampoco entran en la imagen: se montan como en el comando de arriba o en `deploy/compose.yaml`. Sin ellos el servicio responde 503 `model_unavailable`; con `ANDESGUARD_MODEL=r13` corre el modelo compacto anterior. INIT53 necesita unos 1,3 GB de RAM por bloque y varios minutos de CPU (6 min en un M4; mucho más en un CPU de 2 núcleos), así que conviene `ANDESGUARD_GFS_REFRESH_HOURS=6`. Cuando llega un GFS nuevo, el modo vivo sigue sirviendo el pronóstico anterior (`stale: true`, con aviso) mientras el nuevo se calcula en segundo plano; solo la primera vez, sin pronóstico anterior en memoria, una solicitud espera la inferencia completa.

Para publicarla con HTTPS, en un servidor con IP pública, los puertos 80 y 443 abiertos y un dominio que apunte a él (sirve un subdominio gratuito de DuckDNS):

```bash
# desde la raíz del repositorio, con data/static.npz, data/test.npz y app/senderismo_web/services/config.mjs copiados
DOMINIO=demo.ejemplo.org docker compose -f deploy/compose.yaml up -d --build
```

[`deploy/compose.yaml`](../deploy/compose.yaml) pone Caddy delante, que obtiene y renueva el certificado solo. La caché del pronóstico queda en un volumen y sobrevive a los reinicios.

- **Con un túnel de Cloudflare** no hacen falta Caddy, IP pública ni puertos abiertos. Basta el servicio `app`, sin `ports`, en la red de Docker de `cloudflared`, y una ruta pública del túnel hacia `http://<contenedor>:8000`.
- **En una CPU lenta** (probado en un i3 de 2 núcleos a 2,3 GHz), el primer pronóstico en vivo tras cada refresco del GFS tarda unos 45 s, y el primero histórico, unos 43 s. El GFS se refresca con la primera solicitud que llega pasadas 2 h. Un healthcheck que pida `/api/pronostico/laguna69?modo=vivo` cada 5 min, con `timeout` de 160 s, paga esa espera en lugar de un visitante. Tras un reinicio, la caché en disco responde en 1 s.

Después de publicarla:

- En Supabase, *Authentication → URL Configuration*: agregar `https://<dominio>` a las URL de redirección, para que funcione la entrada con Google.
- En la app Android, *Más → Servidor de pronóstico*: poner `https://<dominio>`. CORS ya admite el origen de la app (`https://localhost`).
- El inicio de sesión es obligatorio: para quien pruebe la demo hace falta una cuenta de senderista y otra de rescatista (el rol se asigna en Supabase).
