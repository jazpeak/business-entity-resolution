#!/bin/bash
# K7 cross-encoder on the test shortlist, GPU 1 (PCI order), 2 shards in parallel.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /path/to/Entity/experiments/m011_ensemble
E=/path/to/miniconda3/envs/entity/bin/python
echo "start $(date +%T)" > test_k7.log
for k in 0 1; do
  ( $E /path/to/Entity/experiments/m004_missing_tag/train_score_fp32.py score --parts test --model /path/to/Entity/experiments/m003_k8/artifacts/k7_oof3/model_A0 \
      --data test/k7_in_$k.parquet --out test/k7_scores_$k.parquet --batch 256 --workers 10 > test_k7_$k.log 2>&1; echo "shard $k rc=$? $(date +%T)" >> test_k7.log ) &
done
wait; echo "all done $(date +%T)" >> test_k7.log
