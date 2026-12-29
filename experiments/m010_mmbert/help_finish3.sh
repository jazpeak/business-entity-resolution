#!/bin/bash
# Race: shard 0 from the original job (GPU1) OR the fresh 2-half copy on GPU0 (fast/alt), whichever completes first; then fast/finish.py ONCE.
set -uo pipefail
ROOT=/path/to/Entity; PY=/path/to/miniconda3/envs/entity/bin/python
D=$ROOT/experiments/m010_mmbert; A=$D/artifacts; T=$ROOT/experiments/m010_submit/artifacts; SUB=$ROOT/submissions/m010_mmbert/output; L=$D/help_finish.log; ALT=$D/fast/alt
export M010_TEST_META_ARTIFACTS=$T M010_SUBMISSION_OUT=$SUB FAST_CACHE=$D/fast/cache_mm.parquet CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
echo "race watcher start $(date +%T)" >> $L
while true; do
  if [[ -s "$A/ce_test_scores_0.parquet" ]]; then sleep 20; USE=$A; echo "shard 0 from ORIGINAL job $(date +%T)" >> $L; break; fi
  if grep -q "rc=0" $ALT/log_a.txt 2>/dev/null && grep -q "rc=0" $ALT/log_b.txt 2>/dev/null; then
    "$PY" -c "import polars as pl; pl.concat([pl.read_parquet('$ALT/out_a.parquet'), pl.read_parquet('$ALT/out_b.parquet')]).write_parquet('$ALT/ce_test_scores_0.parquet')"
    mkdir -p $ALT/A; ln -sf $ALT/ce_test_scores_0.parquet $ALT/A/ce_test_scores_0.parquet
    for f in ce_test_scores_1.parquet nce_test_scores.parquet fusion_final.json fusion_final_meta.json; do ln -sf $A/$f $ALT/A/$f; done
    USE=$ALT/A; echo "shard 0 from GPU0 COPY $(date +%T)" >> $L; break
  fi
  sleep 10
done
echo "predict start (fast) $(date +%T)" >> $L
M010_ARTIFACTS=$USE "$PY" $D/fast/finish.py > $D/help_predict.log 2>&1
echo "predict exit $? $(date +%T)" >> $L
