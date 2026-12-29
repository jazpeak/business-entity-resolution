#!/bin/bash
# mmBERT-more test scoring, 10 parts: GPU 1 (free) runs 3 workers over parts 0-8, GPU 0 (shared) runs part 9.
cd /path/to/Entity
E=/path/to/miniconda3/envs/entity/bin/python; D=experiments/m019_mmbert_more
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "start $(date +%T)" > $D/test_chain.log
run() { gpu=$1; shift; for k in "$@"; do CUDA_VISIBLE_DEVICES=$gpu $E experiments/m010_mmbert/train_score.py score --parts test --data $D/test/part_$k.parquet \
          --model $D/model --out $D/test/scores_$k.parquet --batch 256 --workers 6 --offline > $D/test/log_$k.txt 2>&1; echo "part $k rc=$? $(date +%T)" >> $D/test_chain.log; done; }
run 1 0 3 6 & run 1 1 4 7 & run 1 2 5 8 & run 0 9 &
wait; echo "all done $(date +%T)" >> $D/test_chain.log
