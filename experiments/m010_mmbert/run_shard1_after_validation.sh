#!/bin/bash
set -euo pipefail

ROOT=/path/to/Entity
PY=/path/to/miniconda3/envs/entity/bin/python
D=$ROOT/experiments/m010_mmbert
A=$D/artifacts
T=$ROOT/experiments/m010_submit/artifacts
RESULT=$A/results_final.csv
OUT=$A/ce_test_scores_1.parquet

echo "waiting for validation: $(date '+%F %T')"
while [[ ! -s "$RESULT" ]]; do
  if ! pgrep -f "$ROOT/experiments/m010_submit/train_final.py" >/dev/null; then
    echo "validation process ended without $RESULT" >&2
    exit 1
  fi
  sleep 10
done

if [[ -s "$OUT" ]]; then
  echo "skip completed $OUT"
  exit 0
fi

echo "validation complete; starting shard 1: $(date '+%F %T')"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
"$PY" "$D/train_score.py" score --parts test --model "$A/model_A0" \
  --data "$T/ce_test_1.parquet" --out "$OUT" --batch 256 --workers 8
echo "shard 1 complete: $(date '+%F %T')"
