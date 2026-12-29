#!/usr/bin/env bash
set -euo pipefail

cd /path/to/Entity

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

PYTHON=/path/to/miniconda3/envs/entity/bin/python
RUNNER=experiments/m010_mmbert/train_score.py
OUT=experiments/m019_mmbert_more

mkdir -p "$OUT"

"$PYTHON" "$RUNNER" train \
  --parts train \
  --data experiments/m018_bge_more/artifacts/train.parquet \
  --model "$OUT/model" \
  --batch 64 2>&1 | tee "$OUT/train.log"

"$PYTHON" "$RUNNER" score \
  --parts A1a,A1b,holdoutB,dev \
  --data experiments/m013_big_ce/artifacts/score_in_0.parquet \
  --model "$OUT/model" \
  --out "$OUT/scores_0.parquet" \
  --batch 64 --offline 2>&1 | tee "$OUT/score_validation_0.log"

"$PYTHON" "$RUNNER" score \
  --parts A1a,A1b,holdoutB,dev \
  --data experiments/m013_big_ce/artifacts/score_in_1.parquet \
  --model "$OUT/model" \
  --out "$OUT/scores_1.parquet" \
  --batch 64 --offline 2>&1 | tee "$OUT/score_validation_1.log"

"$PYTHON" "$RUNNER" score \
  --parts test \
  --data experiments/m010_submit/artifacts/ce_test_0.parquet \
  --model "$OUT/model" \
  --out "$OUT/test_scores_0.parquet" \
  --batch 64 --offline 2>&1 | tee "$OUT/score_test_0.log"

"$PYTHON" "$RUNNER" score \
  --parts test \
  --data experiments/m010_submit/artifacts/ce_test_1.parquet \
  --model "$OUT/model" \
  --out "$OUT/test_scores_1.parquet" \
  --batch 64 --offline 2>&1 | tee "$OUT/score_test_1.log"

"$PYTHON" - <<'PY' 2>&1 | tee experiments/m019_mmbert_more/verify.log
import polars as pl

expected = {
    "experiments/m019_mmbert_more/scores_0.parquet": 2_079_202,
    "experiments/m019_mmbert_more/scores_1.parquet": 2_079_202,
    "experiments/m019_mmbert_more/test_scores_0.parquet": 5_253_643,
    "experiments/m019_mmbert_more/test_scores_1.parquet": 5_253_643,
}
for path, rows in expected.items():
    df = pl.read_parquet(path)
    assert df.columns == ["s1", "a", "ce_logit"], (path, df.columns)
    assert df.height == rows, (path, df.height, rows)
    assert df.select("s1", "a").unique().height == rows, path
    assert df["ce_logit"].is_finite().all(), path
    print(path, rows, "OK")
PY

date --iso-8601=seconds > "$OUT/COMPLETE"
