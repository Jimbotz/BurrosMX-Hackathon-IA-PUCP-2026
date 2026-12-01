#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
p17_destination=${1:?S3 URI for the worker artifacts}
p17_hours=${2:-10}
p17_stage=${3:-study}
p17_python=${P17B_PYTHON:-/opt/pytorch/bin/python}
p17_runs=train/runs
mkdir -p "$p17_runs/p17b_reports"
exec > >(tee -a "$p17_runs/p17b_reports/worker.log") 2>&1

sync_artifacts() {
  aws s3 sync "$p17_runs/" "$p17_destination/" --no-progress \
    --exclude '*' --include 'p17b_*/*' --exclude '*.tmp' --exclude 'p17b_*/resume.tmp'
}

finish() {
  local status=$?
  trap - EXIT
  kill "$p17_sync_pid" 2>/dev/null || true
  wait "$p17_sync_pid" 2>/dev/null || true
  printf 'worker_exit=%s at %s\n' "$status" "$(date -u +%FT%TZ)"
  printf '%s\n' "$status" > "$p17_runs/p17b_reports/worker_exit_code"
  for attempt in 1 2 3; do
    if sync_artifacts; then break; fi
    sleep 5
  done
  if [[ ${P17B_AWS_STOP:-0} == 1 ]]; then shutdown -h now; fi
  exit "$status"
}
(
  while true; do
    sync_artifacts || true
    sleep 45
  done
) &
p17_sync_pid=$!
trap finish EXIT

nvidia-smi
"$p17_python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)'
"$p17_python" -m pip freeze > "$p17_runs/p17b_reports/environment.txt"
"$p17_python" train/test_p17b.py
"$p17_python" -u train/ronda_p17b.py "$p17_stage" --hours "$p17_hours"
