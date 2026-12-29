#!/bin/bash
# M013: train the big street-aware cross-encoder on the clean pool (GPU 0), same trainer as M004 (fp32 weights, bf16 autocast).
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=/path/to/Entity/experiments/m013_big_ce
echo "train start $(date +%T)"
/path/to/miniconda3/envs/entity/bin/python /path/to/Entity/experiments/m004_missing_tag/train_score_fp32.py train --parts train \
  --model $D/artifacts/model_big --data $D/artifacts/train_1m.parquet --batch 64 --workers 12 > $D/train.log 2>&1
echo "train done $(date +%T) rc=$?"
