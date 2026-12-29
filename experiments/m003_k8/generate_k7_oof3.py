"""Generate K5 membership from OOF3 probabilities without text preparation."""
import hashlib
import os
import time

import lightgbm as lgb
import numpy as np
import polars as pl


ROOT = "/path/to/Entity"
M1 = f"{ROOT}/experiments/m001_pipeline/artifacts"
OUT = f"{ROOT}/experiments/m003_k8/artifacts/k7_oof3"
BASEOUT = f"{ROOT}/experiments/m003_k8/artifacts"
FOLDS = ("A0", "A1a", "A1b")
EXPECTED_ROWS = {"A0": 513905, "A1a": 515193, "A1b": 516341, "holdoutB": 1542233}
M002_POS = {"A0": 239529, "A1a": 239357, "A1b": 240974, "holdoutB": 718124}
os.makedirs(OUT, exist_ok=True)
t0 = time.time()

models = [lgb.Booster(model_file=f"{BASEOUT}/lgbm_oof3_train_not_{fold}.txt") for fold in FOLDS]
features = models[0].feature_name()
assert all(model.feature_name() == features for model in models)

# HoldoutA uses the one model that did not fit the row's S1 partition.
oof = pl.read_parquet(f"{BASEOUT}/oof3_probabilities.parquet").select(
    "s1", "a", "label", "country", "fold", pl.col("p_new_oof3").alias("p_oof3")
)
a = (
    oof.with_columns(ce_rank=pl.col("p_oof3").rank("ordinal", descending=True).over("s1"))
    .filter(pl.col("ce_rank") <= 7)
    .rename({"fold": "ce_part"})
    .with_columns(part=pl.lit("holdoutA"))
)

# HoldoutB is unseen by all fold models; average their probabilities.
b_parts = []
for country in ("US", "India"):
    pairs = pl.read_parquet(
        f"{M1}/pairs__{country}.parquet",
        columns=["s1", "a", "label", "part"] + features,
    ).filter(pl.col("part") == "holdoutB")
    x = pairs.select(features).to_numpy().astype(np.float32)
    pred = np.mean(
        [model.predict(x, num_iteration=766).astype(np.float32) for model in models],
        axis=0,
        dtype=np.float32,
    )
    selected = (
        pairs.select("s1", "a", "label", "part")
        .with_columns(country=pl.lit(country), p_oof3=pl.Series(pred))
        .with_columns(ce_rank=pl.col("p_oof3").rank("ordinal", descending=True).over("s1"))
        .filter(pl.col("ce_rank") <= 7)
        .with_columns(ce_part=pl.lit("holdoutB"))
    )
    b_parts.append(selected)
    print(country, "holdoutB scored", pairs.height, "selected", selected.height, flush=True)

columns = ["s1", "a", "label", "country", "ce_part", "part", "p_oof3", "ce_rank"]
candidates = pl.concat([a.select(columns), *[x.select(columns) for x in b_parts]])

summary = (
    candidates.group_by("ce_part")
    .agg(pair_count=pl.len(), positive_count=pl.col("label").sum())
    .with_columns(
        expected_pair_count=pl.col("ce_part").replace_strict(EXPECTED_ROWS),
        m002_positive_count=pl.col("ce_part").replace_strict(M002_POS),
    )
    .with_columns(
        pair_delta=pl.col("pair_count") - pl.col("expected_pair_count"),
        positive_delta=pl.col("positive_count") - pl.col("m002_positive_count"),
        positive_delta_fraction=(pl.col("positive_count") - pl.col("m002_positive_count"))
        / pl.col("m002_positive_count"),
    )
    .sort("ce_part")
)
country_summary = (
    candidates.group_by("ce_part", "country")
    .agg(pair_count=pl.len(), positive_count=pl.col("label").sum())
    .sort("ce_part", "country")
)

assert summary.filter((pl.col("pair_count") < pl.col("expected_pair_count") * (5/7)) | (pl.col("pair_delta").abs()/pl.col("expected_pair_count") > .01)).is_empty(), summary
assert candidates.select("s1", "a").is_duplicated().sum() == 0
assert candidates.group_by("s1").len()["len"].min() >= 1
assert candidates.group_by("s1").len()["len"].max() <= 7

candidates.write_parquet(f"{OUT}/candidates.parquet", compression="zstd")
summary.write_csv(f"{OUT}/summary.csv")
country_summary.write_csv(f"{OUT}/country_summary.csv")
print(summary)
print(country_summary)
print("elapsed_seconds", round(time.time() - t0, 1), flush=True)
