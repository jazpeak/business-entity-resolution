#!/bin/bash
# Helper (added by the M015 session to finish before the deadline): runs the SAME last steps as run_test.sh.
# 1) name-only mmBERT scoring of the test empty-address pairs on GPU 0 (independent of the two CE shards)
# 2) when ce_test_scores_0/1 + nce_test_scores exist: the M010 predictor with mmBERT artifacts -> submissions/m010_mmbert/output
set -uo pipefail
ROOT=/path/to/Entity; PY=/path/to/miniconda3/envs/entity/bin/python
D=$ROOT/experiments/m010_mmbert; A=$D/artifacts; T=$ROOT/experiments/m010_submit/artifacts; SUB=$ROOT/submissions/m010_mmbert/output
L=$D/help_finish.log; mkdir -p "$SUB"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "nce start $(date +%T)" >> $L
if [[ ! -s "$A/nce_test_scores.parquet" ]]; then
  CUDA_VISIBLE_DEVICES=0 "$PY" "$D/train_score.py" score --parts test --model "$A/model_nce" --data "$T/nce_test.parquet" \
    --out "$A/nce_test_scores.parquet" --batch 256 --workers 8 > $D/help_nce.log 2>&1 || { echo "NCE FAILED $(date +%T)" >> $L; exit 1; }
fi
echo "nce done $(date +%T)" >> $L
until [[ -s "$A/ce_test_scores_0.parquet" && -s "$A/ce_test_scores_1.parquet" ]]; do sleep 20; done
sleep 30   # let the writer close the parquet files
echo "predict start $(date +%T)" >> $L
M010_ARTIFACTS="$A" M010_TEST_META_ARTIFACTS="$T" M010_SUBMISSION_OUT="$SUB" CUDA_VISIBLE_DEVICES=0 \
  "$PY" "$ROOT/experiments/m010_submit/predict_test.py" > $D/help_predict.log 2>&1
echo "predict exit $? $(date +%T)" >> $L
