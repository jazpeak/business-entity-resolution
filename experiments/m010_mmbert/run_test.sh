#!/bin/bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
ROOT=/path/to/Entity
PY=/path/to/miniconda3/envs/entity/bin/python
D=$ROOT/experiments/m010_mmbert
A=$D/artifacts
T=$ROOT/experiments/m010_submit/artifacts
SUB=$ROOT/submissions/m010_mmbert/output
mkdir -p "$SUB"

for k in 0 1; do
  OUT="$A/ce_test_scores_$k.parquet"
  if [[ -s "$OUT" ]]; then
    echo "skip completed $OUT"
    continue
  fi
  "$PY" "$D/train_score.py" score --parts test --model "$A/model_A0" \
    --data "$T/ce_test_$k.parquet" --out "$OUT" --batch 256 --workers 12
done
if [[ ! -s "$A/nce_test_scores.parquet" ]]; then
  "$PY" "$D/train_score.py" score --parts test --model "$A/model_nce" \
    --data "$T/nce_test.parquet" --out "$A/nce_test_scores.parquet" --batch 256 --workers 12
fi

M010_ARTIFACTS="$A" \
M010_TEST_META_ARTIFACTS="$T" \
M010_SUBMISSION_OUT="$SUB" \
"$PY" "$ROOT/experiments/m010_submit/predict_test.py"
