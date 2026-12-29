#!/bin/bash
# mmBERT-more on the 10.5M test shortlist pairs (M004 [MISSING]-tag text, same as the model was trained on), GPU 0, 2 shards, batch 256.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /path/to/Entity
E=/path/to/miniconda3/envs/entity/bin/python; D=experiments/m019_mmbert_more
echo "test start $(date +%T)" > $D/test_chain.log
for k in 0 1; do
  ( $E experiments/m010_mmbert/train_score.py score --parts test --data experiments/m010_submit/artifacts/ce_test_$k.parquet --model $D/model \
      --out $D/test/scores_$k.parquet --batch 256 --workers 8 --offline > $D/test/log_$k.txt 2>&1; echo "shard $k rc=$? $(date +%T)" >> $D/test_chain.log ) &
done
wait; echo "test done $(date +%T)" >> $D/test_chain.log
