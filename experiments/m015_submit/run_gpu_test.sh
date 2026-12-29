#!/bin/bash
# M015: score the test shortlist with the M013 street-aware cross-encoder (model_big), GPU 0, 2 shards. Inputs = M010's [MISSING]-tag test pairs.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /path/to/Entity/experiments/m015_submit
E=/path/to/miniconda3/envs/entity/bin/python
echo "start $(date +%T)" > gpu.log
for k in 0 1; do
  ( $E /path/to/Entity/experiments/m004_missing_tag/train_score_fp32.py score --parts test --model /path/to/Entity/experiments/m013_big_ce/artifacts/model_big \
      --data /path/to/Entity/experiments/m010_submit/artifacts/ce_test_$k.parquet --out artifacts/big_test_scores_$k.parquet --batch 256 --workers 10 > big_$k.log 2>&1
    echo "shard $k rc=$? $(date +%T)" >> gpu.log ) &
done
wait; echo "all done $(date +%T)" >> gpu.log
