#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python "$ROOT/scripts/exp4_snapshot_mixture/predict_snapshot_mixture.py" \
  --run-dir "$ROOT/models" \
  --data-dir "$ROOT/scripts/exp_process" \
  --out-dir "$ROOT/results/exp4_snapshot_mixture"
