#!/bin/bash
# M014: bge-reranker on the clean street-aware set (same data as M013 model_big), GPU 1; then score A1/holdoutB/competitors (same inputs as M013).
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /path/to/Entity/experiments/m014_bge
E=/path/to/miniconda3/envs/entity/bin/python
B=/path/to/Entity/experiments/m013_big_ce/artifacts
echo "train start $(date +%T)" > bge_chain.log
$E train_score_bge.py train --parts train --data $B/train_1m.parquet --model artifacts/model_bge_big --batch 64 --workers 12 > bge_train.log 2>&1
echo "train done $(date +%T) rc=$?" >> bge_chain.log
grep -q "rc=0" bge_chain.log || exit 1
for k in 0 1; do
  ( $E train_score_bge.py score --parts A1a,A1b,holdoutB,dev --data $B/score_in_$k.parquet --model artifacts/model_bge_big --out artifacts/bge_scores_$k.parquet --batch 256 --workers 10 > bge_score_$k.log 2>&1; echo "shard $k rc=$? $(date +%T)" >> bge_chain.log ) &
done
wait; echo "score done $(date +%T)" >> bge_chain.log
