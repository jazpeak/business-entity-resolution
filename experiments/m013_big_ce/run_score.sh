#!/bin/bash
# M013 scoring after training: every shortlist pair of A1a/A1b/holdoutB + dev competitors (M004 text + M008 extra pairs), 2 shards on GPU 0.
cd /path/to/Entity/experiments/m013_big_ce
until grep -q "train done" chain.log; do sleep 30; done
grep -q "rc=0" chain.log || { echo "TRAINING FAILED" > score_chain.log; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E=/path/to/miniconda3/envs/entity/bin/python
$E - <<'PY'
import polars as pl
M4="/path/to/Entity/experiments/m004_missing_tag/artifacts"; M8="/path/to/Entity/experiments/m008_whats_left/artifacts"
cols=["s1","a","label","ce_part","name1","addr1","name2","addr2"]
d=pl.concat([pl.read_parquet(f"{M4}/ce_candidates_tag.parquet").filter(pl.col("ce_part").is_in(["A1a","A1b","holdoutB"])).select(cols),
             pl.read_parquet(f"{M4}/ce_dev_competitors_B_tag.parquet").select(cols),
             pl.read_parquet(f"{M8}/ce_new_tag.parquet").select(cols)], how="vertical_relaxed").unique(["s1","a"]).with_row_index("i")
for k in range(2): d.filter(pl.col("i")%2==k).drop("i").write_parquet(f"artifacts/score_in_{k}.parquet")
print("pairs to score", d.height)
PY
echo "score start $(date +%T)" > score_chain.log
for k in 0 1; do
  ( $E /path/to/Entity/experiments/m004_missing_tag/train_score_fp32.py score --parts A1a,A1b,holdoutB,dev --model artifacts/model_big \
      --data artifacts/score_in_$k.parquet --out artifacts/big_scores_$k.parquet --batch 256 --workers 10 > score_$k.log 2>&1; echo "shard $k rc=$? $(date +%T)" >> score_chain.log ) &
done
wait; echo "score done $(date +%T)" >> score_chain.log
