#!/bin/bash
# Take parts 6,7,8 off the GPU1 queues: score them on GPU 0 now; a watcher kills any GPU1 process that later starts one of these parts.
cd /path/to/Entity
E=/path/to/miniconda3/envs/entity/bin/python; D=experiments/m019_mmbert_more
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for k in 6 7 8; do
  ( CUDA_VISIBLE_DEVICES=0 $E experiments/m010_mmbert/train_score.py score --parts test --data $D/test/part_$k.parquet --model $D/model \
      --out $D/test/scores_$k.parquet --batch 256 --workers 6 --offline > $D/test/log_${k}_gpu0.txt 2>&1; echo "part $k (gpu0) rc=$? $(date +%T)" >> $D/test_chain.log ) &
done
( while pgrep -f "run_test_split.sh" >/dev/null; do
    for k in 6 7 8; do
      for p in $(ps -eo pid,args | awk -v k=$k '$2 ~ /python$/ && $0 ~ ("part_" k ".parquet") && $0 ~ ("log_" k ".txt") {print $1}'); do :; done
      for p in $(ps -eo pid,args | awk -v k=$k '$2 ~ /python$/ && $0 ~ ("test/part_" k ".parquet") {print $1}'); do
        e=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep "^CUDA_VISIBLE_DEVICES=" | cut -d= -f2); [ "$e" = "1" ] && kill $p && echo "killed GPU1 duplicate of part $k $(date +%T)" >> $D/test_chain.log
      done
    done; sleep 10; done ) &
wait
