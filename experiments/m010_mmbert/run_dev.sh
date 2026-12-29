#!/bin/bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
ROOT=/path/to/Entity
PY=/path/to/miniconda3/envs/entity/bin/python
D=$ROOT/experiments/m010_mmbert
M4=$ROOT/experiments/m004_missing_tag/artifacts
M8=$ROOT/experiments/m008_whats_left/artifacts
A=$D/artifacts
mkdir -p "$A"

"$PY" "$D/train_score.py" train --parts A0 --model "$A/model_A0" \
  --data "$M4/ce_candidates_tag.parquet" --batch 32 --workers 12
"$PY" "$D/train_score.py" score --parts A1a,A1b --model "$A/model_A0" \
  --data "$M4/ce_candidates_tag.parquet" --out "$A/ce_A1.parquet" --batch 256 --workers 12
"$PY" "$D/train_score.py" score --parts holdoutB --model "$A/model_A0" \
  --data "$M4/ce_candidates_tag.parquet" --out "$A/ce_holdoutB.parquet" --batch 256 --workers 12
"$PY" "$D/train_score.py" score --parts dev --model "$A/model_A0" \
  --data "$M4/ce_dev_competitors_B_tag.parquet" --out "$A/ce_dev_competitors_B_scores.parquet" --batch 256 --workers 12
"$PY" "$D/train_score.py" score --parts A1a,A1b,holdoutB,dev --model "$A/model_A0" \
  --data "$M8/ce_new_tag.parquet" --out "$A/ce_new_scores.parquet" --batch 256 --workers 12

"$PY" "$D/train_score.py" train --parts train --model "$A/model_nce" \
  --data "$M8/nce_train.parquet" --batch 32 --workers 12
"$PY" "$D/train_score.py" score --parts A1a,A1b,holdoutB,dev --model "$A/model_nce" \
  --data "$M8/nce_score.parquet" --out "$A/nce_scores.parquet" --batch 256 --workers 12

M010_CE_ARTIFACTS="$A" \
M010_NCE_ARTIFACTS="$A" \
M010_META_ARTIFACTS="$M8" \
M010_OUT="$A" \
"$PY" "$ROOT/experiments/m010_submit/train_final.py"
