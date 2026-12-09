# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

BurrosMX entry for Hackathon IA PUCP 2026. It has two parts, and the second must use the first:

1. **Model:** downscales GFS (17×13, ~27 km) to WRF (70×35, 3 km) for RH, T, U and V over the Cordillera Blanca. It is a Kaggle competition.
2. **Product, AndesGuard AI:** one web/mobile frontend with two profiles. **Senda** handles hiking route planning. **AndesSAR** handles search-and-rescue planning. Capacitor wraps the same frontend as an Android app. The obsolete **QuemaSegura** prototype (`app/quema_segura.py`, `app/web/`) is still in the repo.

Competition rules that constrain changes: the product must run the **same weights** as the Kaggle submission, and training must use only official data. `app/gfs_forecast.py` and Open-Meteo are for the product only. Code, docs and commit messages are in Spanish. Keep to that.

## Commands

Python 3.11–3.13 with `.venv` (`requirements.txt`). `requirements-weather.lock.txt` pins the CPU-only production weather service on Python 3.13, the version the Docker image uses. Node 22+ runs the JS tests. There is no npm test script and no linter config.

```bash
python app/senderismo.py                     # serves the app + APIs on :8000 (PORT env). Open /#perfiles, /#inicio (Senda), /#sar
deploy/start_weather.sh --check              # checks deps, data and the active model without starting
docker build -t andesguard .   # data/, the INIT53 weights and model_assets/ are mounted, never baked in: see the docker run in docs/WEATHER_DEPLOYMENT.md §12
DOMINIO=<domain> docker compose -f deploy/compose.yaml up -d --build                                       # public, HTTPS via Caddy

# Tests
node --test app/senderismo_web/*.test.mjs app/senderismo_web/sar/*.test.mjs app/test_plan_senderismo.mjs app/test_acceso_senderismo.mjs "app/tests/tracking/*.test.mjs"
node --test --test-name-pattern "<name>" app/senderismo_web/sar/report.test.mjs     # single JS test
python app/test_riesgo.py
cd app && python -m unittest discover -s tests/weather -p "test_*.py"                  # weather service (~200 tests, ~1 min)
cd app && python -m unittest discover -s tests/weather -p "test_cache.py"              # single module
git diff --check
```

- The weather integration tests skip unless `data/static.npz` and `data/test.npz` exist (Kaggle data, not in git). Unit tests use fake clients and models, so they make no network or Open-Meteo calls. The real-data integration tests compare against R13 goldens, so they pin the shared service to R13 with `servicio_r13()` (`_comun.py`); INIT53 parity is checked separately (`models/validaciones/`, `evidence/full_replay_report.json`).
- E2E tests need `playwright-core` installed in a separate folder (it is not a project dependency). They are `app/tests/sar-report.e2e.mjs` and `app/tests/tracking/e2e/*.e2e.mjs`. They launch Microsoft Edge by default: `PW_CHANNEL=chrome` selects Chrome and `HEADED=1` shows the window. `app/tests/tracking/offline.test.html` (IndexedDB) only runs in a browser, through `local.e2e.mjs`. The Supabase RLS test (`supabase/tests/rls.test.mjs`) and the demo-data check (`supabase/tests/seed_demo.test.mjs`, for `supabase/seed_demo.sql`, fictitious people only) need PGlite, also in a separate folder. See the header comment of each file.
- Model activation: run `cd app && python -m weather.activar --estado | <id> | --revertir`, and validate first with `python -m weather.validar_modelo <id> --inferencia`.
- Android: `scripts/preparar_android.py` builds `mobile-dist/` from `app/senderismo_web` plus the cartography, and `scripts/actualizar_android.ps1 [-Instalar]` syncs Capacitor and builds with Gradle. It needs JDK 21.
- Training experiments live in `train/`, documented in `GUIA_EQUIPO.md` §9 and the `LEEME_*.md` files. Example: `python train/exp.py --name X --fold 0 ...`. `train/rondas/*.sh` are bash scripts, not zsh.

## Architecture

**Server:** `app/senderismo.py` uses stdlib `http.server` only, with no framework. It serves:
- static files from `app/senderismo_web/`
- map tiles from `app/cartografia_senderismo/region.sqlite` at `/teselas/{satelite|relieve}/z/x/y`
- `GET /api/pronostico/<ruta>?modo=vivo|historico`
- everything under `/api/meteo/*`, delegated to `app/weather/api.py:atender`

Imports such as `from weather import ...` and `from riesgo import ...` assume `app/` is on `sys.path`, so run scripts from the repo root as `python app/...`, or with `cd app && python -m ...`.

**Weather service (`app/weather/`):** a shared pipeline used by every consumer:
- `openmeteo.py` downloads GFS (one shared download, refreshed about every 2 h, with rate-limit backoff). One full-grid download costs about 221 calls of Open-Meteo's free 5,000/h quota, so never fetch per user request.
- `forecast.ServicioMeteo` produces a cached prediction block (memory plus disk at `~/.cache/andesguard-weather`), keyed on GFS content and `model_version`.
- Each consumer then takes windows from that block.

Modes:
- `vivo`: live Open-Meteo data
- `historico`: the official `data/test.npz`, anchored at 2024-07-15
- `archivo`: Open-Meteo archive data
- `demo`: synthetic, frontend only

How models load:
- `models/registry.json` selects the active model. `ANDESGUARD_MODEL` overrides it.
- `manifiesto.py` validates artifacts and computes `model_version`, a hash of only what changes predictions.
- `adaptadores.py` loads the members, and `combinacion.py` combines them.
- The active model is **INIT53**, the Kaggle submission (0.52746 public): FUSION41 (214 networks, 15 blend stages) plus frozen correctors. Registry class `motor_init53` (`app/weather/init53_vivo.py`) wraps the team's engine `train/reproducibility/fusion41_engine.py`, which runs each network group in a `worker.py` subprocess. The weights (2.2 GB, gitignored) live in `models/{fusion41,r17,r30,data01_data03}/` and come from the team Drive (link in README). The engine finds members by name anywhere under `models/` and checks every sha256. It needs `model_assets/` (`--freeze-only`, built from `train.npz`), `scikit-learn` and `lightgbm`. A live block takes ~6 min on an M4 CPU.
- INIT53 only predicts the hours Kaggle scores (every 3 h UTC). `MotorINIT53.predecir` interpolates the hours in between: a product layer, not evaluated. Do not present those hours as scored.
- **R13 compacto** (7 checkpoints in `models/senderismo/`, `modelo_r12.Corrida12`) is the previous provisional model, kept as `anterior`. `ANDESGUARD_MODEL=r13` runs it without the INIT53 weights. Never label R13 output as INIT53 or attribute INIT53's score to R13. The second Kaggle selection, SPLIT81 TU (0.52787), is `version="split81_tu"` in the engine and is not wired into the app.
- `app/weather/init53.py` is separate: the exact submission (archived FUSION41 output + correctors) for 15 Jul 2024, served by `/api/meteo/grid?model=init53` for the comparador.
- The root-level `modelo*.py` files are model code that both `train/` and the product import. Do not move them. `train/reproducibility/` is the team's delivery package (engine, recipes, original trainers); edit it as little as possible.
- All config is in `weather/config.py` and comes from `ANDESGUARD_*` env vars.

API contracts are in `docs/WEATHER_API.md`. Model swapping is in `docs/MODEL_INTEGRATION.md`.

**Grid conventions:** these are easy to get wrong.
- Variable order is always `RH %, T K, U, V m/s`.
- GFS row 0 is **north**. WRF and the DEM have row 0 **south**. Column 0 is west in both.
- `times` are `YYYYMMDDHH` in UTC. Peru time is UTC−5.
- Points use the nearest cell with no interpolation (`riesgo.celda`, `weather/spatial.py`). Missing values are `null`, never zero.

**Frontend (`app/senderismo_web/`):** plain ES modules (`.mjs`) with no build step, no framework and vendored libs. Do not introduce React or a bundler.
- `app.js` is the hash router and global navigation for both profiles.
- Senda modules are at the top level: `plan.mjs`, `secciones.mjs`, `combinar.mjs`, `terreno.mjs` (MapLibre 3D), `clima.mjs` (the Clima tab: live model/GFS map by hour plus a 48 h series at a tapped point) and `comparador.mjs` (side-by-side GFS vs model, including INIT53).
- Planear (`#planificador`) is map-first: `terreno.mjs` `onPick` makes labels and trails tappable, and `select()` changes the destination without rebuilding the map. User-triggered camera moves go through `frame(..., animate)` with `freezeElevation`. A plain `easeTo` over terrain leaves MapLibre 5's elevation frozen at 0 and the camera ends far too close.
- `sar/` holds AndesSAR (Leaflet 2D). Its pure logic and its `*-ui.mjs` files are separate, and each logic module has a `*.test.mjs`.
- `tracking/` handles GPS, offline storage in IndexedDB and SOS. The trip state lives in `tracking/seguimiento.mjs`, not in the screen: the **Seguir** tab (`#seguimiento/<ruta>`) only mounts a view, so GPS keeps recording across tabs. `tracking/prueba.html` mounts the same view for the e2e tests.
- `services/` wraps Supabase for auth, expeditions, incidents, missions, people and sync. One account serves both profiles (`#cuenta`, `cuenta.mjs`); the rescuer role is assigned only server-side. With a session, the role picks the section: `navigate` sends a `rescuer` to `#sar` and a `hiker` to `#inicio`, and it redirects `#perfiles` and the other profile's pages (only `#cuenta` is shared). So the profile picker and free switching between profiles only exist without accounts. Signing in is required: `app.js` shows only `mountLogin` until there is a session (without `config.mjs` the app runs without accounts). The e2e helper (`app/tests/tracking/e2e/browser.mjs`) hides `config.mjs` so tests stay offline unless `E2E_PASSWORD` is set. Copy `services/config.example.mjs` to `config.mjs`, which is gitignored.

Rules for the frontend:
- A new hash route touches `navigate` in `app.js` (the cleanup at its top and the `navPage` mapping that drives the bottom bar). An AndesSAR page also goes in `SAR_PAGES` (`sar/navigation.mjs`) and `sar/index.mjs`.
- Every frontend call to `/api` goes through `apiUrl()` in `api.mjs`. The web build uses the same origin; Android uses a configured base URL, with the server allowing it through `ANDESGUARD_CORS_ORIGINS`.
- Bump `CACHE` in `sw.js` and update its precache list whenever served assets change.
- The localStorage keys `andesguard:sar:missions:v1` and `andesguard:sar:equipment:v1` are persisted schemas. Do not change them without a migration.

**Backend data:** `supabase/migrations/` defines tables and RLS for GPS positions, expeditions, SOS incidents, missions and each member's real route (`expedition_members.route_status`, set by `tracking/ruta-real.mjs`; `expeditions.route_id` is only the route chosen at the start), the rescue info card (`emergency_info`, visible to rescuers only while the person needs rescue) and who a mission searches for and who leads it (`missions.subject_user_id`, `assigned_to`). See `docs/GPS_BACKEND.md` for the full schema.

## Gotchas

- On macOS, torch and LightGBM each ship a `libomp`. Two copies in one engine worker hang or crash it (SIGSEGV), so `init53_vivo._motor` points `DYLD_LIBRARY_PATH` at `torch/lib` before the workers start.
- `.gitattributes` marks `models/**` and `modelo*.py` as `-text` because their sha256 is pinned in `registry.json` and `manifiesto.py`. If a line-ending conversion changes their bytes, the model refuses to activate. Don't reformat or re-save them.

- `.gitignore` excludes `*.npz`, `*.csv`, `data/*` and `models/*.pt`. The shipped weights under `models/senderismo/` were committed with `git add -f`. Do the same for any new final weights.
- Windows `python -m http.server` serves `.mjs` as `text/plain`. Use `app/senderismo.py` or `node app/tests/serve.mjs`.
- Validate with a temporal split, never a random one. The metric is `1 − mean(RMSE_v / scale_v)` with scales RH 25.360, T 2.0652, U 2.6776, V 2.0876.
- SAR windows are compatibility checks against user limits, not safety guarantees. Use fictitious incidents only.
