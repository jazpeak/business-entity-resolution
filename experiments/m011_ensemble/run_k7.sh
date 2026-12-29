#!/bin/bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=/path/to/Entity/experiments/m011_ensemble
/path/to/miniconda3/envs/entity/bin/python /path/to/Entity/experiments/m004_missing_tag/train_score_fp32.py score --parts A1a,A1b,holdoutB,dev \
  --model /path/to/Entity/experiments/m003_k8/artifacts/k7_oof3/model_A0 --data $D/artifacts/k7_missing.parquet --out $D/artifacts/k7_missing_scores.parquet --batch 256 --workers 12 > $D/k7_score.log 2>&1
echo "k7 score rc=$?" >> $D/k7_score.log
