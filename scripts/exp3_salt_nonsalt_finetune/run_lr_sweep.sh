#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT_ROOT="$ROOT/results/exp3_salt_nonsalt_finetune"

# Exact learning rates reported in the manuscript table R5B.
for LR in 0.0005 0.00065 0.0008 0.0011; do
  echo "=== fine-tune lr=${LR} ==="
  python "$HERE/finetune_salt_nonsalt.py" \
    --lr "$LR" \
    --out-root "$OUT_ROOT/lr${LR}"
done

python "$HERE/collect_table_r5b.py" --results-root "$OUT_ROOT" --out "$OUT_ROOT/Table_R5B_finetune.csv"
