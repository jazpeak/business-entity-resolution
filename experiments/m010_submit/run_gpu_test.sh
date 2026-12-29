#!/bin/bash
# M010 test scoring on GPU 0: M004 cross-encoder on the 2 shortlist shards + name-only cross-encoder on empty-address pairs, in parallel.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E=/path/to/miniconda3/envs/entity/bin/python
TS=/path/to/Entity/experiments/m004_missing_tag/train_score_fp32.py
D=/path/to/Entity/experiments/m010_submit/artifacts
M4=/path/to/Entity/experiments/m004_missing_tag/artifacts/model_A0
MN=/path/to/Entity/experiments/m008_whats_left/artifacts/model_nce
for k in 0 1; do
  ( $E $TS score --parts test --model $M4 --data $D/ce_test_$k.parquet --out $D/ce_test_scores_$k.parquet --batch 256 --workers 10 > ce_$k.log 2>&1; echo "[ce$k] rc=$? $(date +%T)" ) &
done
( $E $TS score --parts test --model $MN --data $D/nce_test.parquet --out $D/nce_test_scores.parquet --batch 512 --workers 10 > nce.log 2>&1; echo "[nce] rc=$? $(date +%T)" ) &
wait; echo "[gpu] all done $(date +%T)"
