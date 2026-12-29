#!/bin/bash
# M008 GPU jobs on GPU 0: (1) score new shortlist pairs with the M004 cross-encoder; (2) train + score the name-only cross-encoder. Run in parallel.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E=/path/to/miniconda3/envs/entity/bin/python
TS=/path/to/Entity/experiments/m004_missing_tag/train_score_fp32.py
D=/path/to/Entity/experiments/m008_whats_left/artifacts
( echo "[ce10] start $(date +%T)"
  $E $TS score --parts A1a,A1b,holdoutB,dev --model /path/to/Entity/experiments/m004_missing_tag/artifacts/model_A0 --data $D/ce_new_tag.parquet --out $D/ce_new_scores.parquet --batch 256 --workers 12 > ../m008_whats_left/ce10.log 2>&1
  echo "[ce10] done $(date +%T) rc=$?" ) &
( echo "[nce] train start $(date +%T)"
  $E $TS train --parts train --model $D/model_nce --data $D/nce_train.parquet --batch 64 --workers 12 > ../m008_whats_left/nce_train.log 2>&1
  echo "[nce] score start $(date +%T) rc=$?"
  $E $TS score --parts A1a,A1b,holdoutB,dev --model $D/model_nce --data $D/nce_score.parquet --out $D/nce_scores.parquet --batch 512 --workers 12 > ../m008_whats_left/nce_score.log 2>&1
  echo "[nce] done $(date +%T) rc=$?" ) &
wait
echo "[gpu] all done $(date +%T)"
