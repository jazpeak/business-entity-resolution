#!/bin/bash
# M004 missing-tag test on GPU 0: retrain cross-encoder on A0 (tagged input) -> score A1, holdoutB, dev competitors -> fusion (A1a) -> tune (A1b) -> holdoutB once.
set -e
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E=/path/to/miniconda3/envs/entity/bin/python
D=/path/to/Entity/experiments/m004_missing_tag
cd $D
echo "[m004] train start $(date +%T)"
$E train_score_fp32.py train --parts A0 --model $D/artifacts/model_A0 --data $D/artifacts/ce_candidates_tag.parquet > $D/train.log 2>&1
echo "[m004] score A1 $(date +%T)"
$E train_score_fp32.py score --parts A1a,A1b --model $D/artifacts/model_A0 --data $D/artifacts/ce_candidates_tag.parquet --out $D/artifacts/ce_A1.parquet --batch 256 > $D/score.log 2>&1
echo "[m004] score holdoutB $(date +%T)"
$E train_score_fp32.py score --parts holdoutB --model $D/artifacts/model_A0 --data $D/artifacts/ce_candidates_tag.parquet --out $D/artifacts/ce_holdoutB.parquet --batch 256 >> $D/score.log 2>&1
echo "[m004] score dev competitors $(date +%T)"
$E train_score_fp32.py score --parts dev --model $D/artifacts/model_A0 --data $D/artifacts/ce_dev_competitors_B_tag.parquet --out $D/artifacts/ce_dev_competitors_B_scores.parquet --batch 256 >> $D/score.log 2>&1
echo "[m004] fusion + holdoutB $(date +%T)"
cd $D && $E fusion_tag.py > fusion.log 2>&1
echo "[m004] all done $(date +%T)"
