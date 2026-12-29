#!/bin/bash
# bge-more (M018) on the 10.5M test shortlist pairs (M004 [MISSING]-tag text), GPU 1, 3 shards in parallel.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /path/to/Entity/experiments/m018_bge_more
E=/path/to/miniconda3/envs/entity/bin/python; TS=/path/to/Entity/experiments/m014_bge/train_score_bge.py
echo "test start $(date +%T)" > test_chain.log
for k in 0 1 2; do
  ( $E $TS score --parts test --data test/in_$k.parquet --model artifacts/model_bge_more --out test/scores_$k.parquet --batch 256 --workers 8 > test/log_$k.txt 2>&1; echo "shard $k rc=$? $(date +%T)" >> test_chain.log ) &
done
wait; echo "test done $(date +%T)" >> test_chain.log
