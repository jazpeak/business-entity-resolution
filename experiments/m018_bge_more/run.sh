#!/bin/bash
# M018: bge-reranker on the bigger clean set (GPU 1, idle), then score A1/holdoutB/competitors with the same inputs as M013/M014.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /path/to/Entity/experiments/m018_bge_more
E=/path/to/miniconda3/envs/entity/bin/python; TS=/path/to/Entity/experiments/m014_bge/train_score_bge.py
B=/path/to/Entity/experiments/m013_big_ce/artifacts
echo "train start $(date +%T)" > chain.log
$E $TS train --parts train --data artifacts/train.parquet --model artifacts/model_bge_more --batch 64 --workers 12 > train.log 2>&1
echo "train done $(date +%T) rc=$?" >> chain.log
grep -q "rc=0" chain.log || exit 1
for k in 0 1; do
  ( $E $TS score --parts A1a,A1b,holdoutB,dev --data $B/score_in_$k.parquet --model artifacts/model_bge_more --out artifacts/scores_$k.parquet --batch 256 --workers 10 > score_$k.log 2>&1; echo "shard $k rc=$? $(date +%T)" >> chain.log ) &
done
wait; echo "score done $(date +%T)" >> chain.log
