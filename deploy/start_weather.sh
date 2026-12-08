#!/usr/bin/env bash
# Arranque del servicio meteorológico de AndesGuard AI (app/senderismo.py).
# Reutiliza un entorno ya instalado. NO instala dependencias ni descarga datos: solo comprueba y arranca.
#   deploy/start_weather.sh            # comprueba y arranca
#   deploy/start_weather.sh --check    # solo comprueba
# Variables: PYTHON (por defecto .venv-weather o python3), ENV_FILE (por defecto deploy/weather.env si existe).
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_FILE="${ENV_FILE:-deploy/weather.env}"
if [[ -f "$ENV_FILE" ]]; then set -a; source "$ENV_FILE"; set +a; fi
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for c in .venv-weather/bin/python "$HOME/.venv-weather/bin/python" python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
fallo=0
ok()  { echo "  OK   $*"; }
mal() { echo "  FALTA $*"; fallo=1; }
echo "Comprobando requisitos (python: $PY)"
"$PY" -c 'import sys; assert sys.version_info >= (3, 11)' 2>/dev/null && ok "Python $("$PY" -V 2>&1)" || mal "Python >= 3.11"
for m in numpy torch requests; do
  "$PY" -c "import $m" 2>/dev/null && ok "módulo $m" || mal "módulo $m (pip install -r requirements-weather.lock.txt)"
done
"$PY" -c 'import torch, sys; v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]); sys.exit(v < (2, 6))' 2>/dev/null \
  && ok "torch >= 2.6 (weights_only)" || mal "torch >= 2.6"
DATA="${ANDESGUARD_DATA_DIR:-data}"
[[ -f "$DATA/static.npz" ]] && ok "$DATA/static.npz" || mal "$DATA/static.npz (dataset oficial; ver docs/INFERENCE.md)"
[[ -f "$DATA/test.npz" ]] && ok "$DATA/test.npz (modo histórico)" || echo "  AVISO $DATA/test.npz ausente: solo modo vivo"
[[ -f "${ANDESGUARD_MODEL_REGISTRY:-models/registry.json}" ]] && ok "registro de modelos" || mal "registro de modelos"
if [[ $fallo -eq 0 ]]; then
  # Política de activación + sha256 de artefactos, sin cargar pesos ni inferir
  EST="$(mktemp)"; trap 'rm -f "$EST"' EXIT
  (cd app && "$PY" -m weather.activar --estado >"$EST" 2>/dev/null) || true
  EST="$EST" "$PY" - <<'PY' && ok "modelo activo autorizado y validado" || mal "modelo activo (ver: cd app && python -m weather.activar --estado)"
import json, os, sys
e = json.load(open(os.environ['EST']))
i = e.get('ANDESGUARD_MODEL') or e['activo']
m = e['modelos'].get(i, {})
print(f"       activo: {i}  model_version_validada: {m.get('model_version_validada')}")
sys.exit(0 if m.get('activable') else 1)
PY
fi
[[ $fallo -eq 0 ]] || { echo "Requisitos incompletos: no se arranca."; exit 1; }
[[ "${1:-}" == "--check" ]] && { echo "Comprobación completa."; exit 0; }
echo "Arrancando en el puerto ${PORT:-8000} (Ctrl+C para detener)"
rm -f "$EST"; trap - EXIT
exec "$PY" app/senderismo.py
