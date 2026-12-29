#!/bin/bash
# Replaces help_finish.sh's last step: when both mmBERT test shards exist, run fast/finish.py on the precomputed feature cache
# (same code as m010_submit/predict_test.py, split in two). Falls back to the full original predictor if the fast prep failed.
set -uo pipefail
ROOT=/path/to/Entity; PY=/path/to/miniconda3/envs/entity/bin/python
D=$ROOT/experiments/m010_mmbert; A=$D/artifacts; T=$ROOT/experiments/m010_submit/artifacts; SUB=$ROOT/submissions/m010_mmbert/output; L=$D/help_finish.log
export M010_ARTIFACTS=$A M010_TEST_META_ARTIFACTS=$T M010_SUBMISSION_OUT=$SUB FAST_CACHE=$D/fast/cache_mm.parquet CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
echo "fast watcher start $(date +%T)" >> $L
until [[ -s "$A/ce_test_scores_0.parquet" && -s "$A/ce_test_scores_1.parquet" ]]; do sleep 10; done
sleep 20
echo "shards present $(date +%T)" >> $L
until grep -q "prep exit" $D/fast/prep_mm.log 2>/dev/null; do sleep 5; done
if grep -q "prep exit 0" $D/fast/prep_mm.log; then
  echo "predict start (fast) $(date +%T)" >> $L
  "$PY" $D/fast/finish.py > $D/help_predict.log 2>&1
else
  echo "fast prep failed -> full predictor $(date +%T)" >> $L
  "$PY" $ROOT/experiments/m010_submit/predict_test.py > $D/help_predict.log 2>&1
fi
echo "predict exit $? $(date +%T)" >> $L
