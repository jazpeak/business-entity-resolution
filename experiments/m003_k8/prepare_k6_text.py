"""Attach text to K5 OOF3 candidates and build OOF3-ranked dev competitors."""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = "/path/to/Entity"
M1 = f"{ROOT}/experiments/m001_pipeline/artifacts"
OUT = f"{ROOT}/experiments/m003_k8/artifacts/k6_oof3"
BASEOUT = f"{ROOT}/experiments/m003_k8/artifacts"
sys.path.insert(0, f"{ROOT}/experiments/common")
from erdata import load  # noqa: E402

t0 = time.time()
s1, aux, _, _ = load()
v1 = s1.select(s1="entity_id", name1="business_name", addr1="business_address")
v2 = aux.select(a="entity_id", name2="business_name", addr2="business_address")

candidates = pl.read_parquet(f"{OUT}/candidates.parquet")
assert candidates.group_by("s1").len()["len"].min() >= 1
assert candidates.group_by("s1").len()["len"].max() <= 6
text = candidates.join(v1, on="s1", validate="m:1").join(v2, on="a", validate="m:1")
assert text.height == candidates.height
assert not text.select("name1", "addr1", "name2", "addr2").null_count().sum_horizontal().sum()
text.write_parquet(f"{OUT}/ce_candidates.parquet", compression="zstd")

models = [
    lgb.Booster(model_file=f"{BASEOUT}/lgbm_oof3_train_not_{fold}.txt")
    for fold in ("A0", "A1a", "A1b")
]
features = models[0].feature_name()
target_aux = candidates.filter(pl.col("ce_part") == "holdoutB").select("a").unique()
competitors = []
for country in ("US", "India"):
    pairs = pl.read_parquet(
        f"{M1}/pairs__{country}.parquet",
        columns=["s1", "a", "label", "part"] + features,
    ).filter(pl.col("part") == "dev")
    x = pairs.select(features).to_numpy().astype(np.float32)
    pred = np.mean(
        [model.predict(x, num_iteration=766).astype(np.float32) for model in models],
        axis=0,
        dtype=np.float32,
    )
    top = (
        pairs.select("s1", "a", "label", "part")
        .with_columns(country=pl.lit(country), p_oof3=pl.Series(pred))
        .with_columns(ce_rank=pl.col("p_oof3").rank("ordinal", descending=True).over("s1"))
        .filter(pl.col("ce_rank") <= 6)
        .join(target_aux, on="a", how="semi")
        .with_columns(ce_part=pl.lit("dev"))
    )
    competitors.append(top)
    print(country, pairs.height, top.height, flush=True)

comp = pl.concat(competitors)
assert comp.select("s1", "a").is_duplicated().sum() == 0
comp_text = comp.join(v1, on="s1", validate="m:1").join(v2, on="a", validate="m:1")
assert comp_text.height == comp.height
assert not comp_text.select("name1", "addr1", "name2", "addr2").null_count().sum_horizontal().sum()
comp_text.write_parquet(f"{OUT}/dev_competitors_B.parquet", compression="zstd")

summary = pl.DataFrame({
    "artifact": ["candidates", "dev_competitors_B"],
    "rows": [text.height, comp_text.height],
    "positives": [text["label"].sum(), comp_text["label"].sum()],
})
summary.write_csv(f"{OUT}/text_prep_summary.csv")
print(summary)
print("elapsed_seconds", round(time.time() - t0, 1), flush=True)
