"""M001 lead #4: suppress all assignments for S1 records predicted to be singletons.

The gate uses only score/competition aggregates available at inference time.  It is
trained and thresholded with out-of-fold predictions on holdoutA, then evaluated
once on holdoutB with the baseline pair matcher and decoder left frozen.
"""
import hashlib
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, COUNTRIES  # noqa: E402

OUT = "artifacts"
TAU = 0.6
DELTA = 0.3
T0 = time.time()
log = lambda m: print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)

FEATURES = [
    "cand_n", "cand_p_max", "cand_p_mean", "cand_p2", "cand_gap12",
    "cand_above_02", "cand_above_04", "cand_above_06", "cand_above_08",
    "owned_n", "owned_p_max", "owned_p_mean", "owned_margin_min",
    "owned_margin_mean", "accepted_n", "accepted_p_max", "accepted_p_mean",
    "accepted_margin_min", "accepted_margin_mean",
]
PARAMS = dict(
    objective="binary", metric="binary_logloss", learning_rate=0.03,
    num_leaves=31, min_data_in_leaf=500, feature_fraction=0.85,
    bagging_fraction=0.85, bagging_freq=1, lambda_l2=2.0,
    num_threads=48, verbose=-1, seed=41,
)


def part_of(entity_id):
    return "holdoutA" if int(hashlib.sha1(entity_id.encode()).hexdigest()[8:16], 16) % 2 == 0 else "holdoutB"


def make_s1_features(scores, universe):
    ranked = scores.with_columns(
        owner_rank=pl.col("p").rank("ordinal", descending=True).over("a")
    )
    second = ranked.filter(pl.col("owner_rank") == 2).select("a", p2_owner="p")
    ranked = ranked.join(second, on="a", how="left").with_columns(
        pl.col("p2_owner").fill_null(0.0),
    )
    ranked = ranked.with_columns(owner_margin=pl.col("p") - pl.col("p2_owner"))
    owned = ranked.filter(pl.col("owner_rank") == 1)
    accepted = owned.filter((pl.col("p") >= TAU) & (pl.col("owner_margin") >= DELTA))

    cand = ranked.group_by("s1").agg(
        cand_n=pl.len(), cand_p_max=pl.col("p").max(), cand_p_mean=pl.col("p").mean(),
        cand_p2=pl.col("p").top_k(2).min(),
        cand_above_02=(pl.col("p") >= 0.2).sum(), cand_above_04=(pl.col("p") >= 0.4).sum(),
        cand_above_06=(pl.col("p") >= 0.6).sum(), cand_above_08=(pl.col("p") >= 0.8).sum(),
    ).with_columns(cand_gap12=pl.col("cand_p_max") - pl.col("cand_p2"))
    own = owned.group_by("s1").agg(
        owned_n=pl.len(), owned_p_max=pl.col("p").max(), owned_p_mean=pl.col("p").mean(),
        owned_margin_min=pl.col("owner_margin").min(), owned_margin_mean=pl.col("owner_margin").mean(),
    )
    acc = accepted.group_by("s1").agg(
        accepted_n=pl.len(), accepted_p_max=pl.col("p").max(), accepted_p_mean=pl.col("p").mean(),
        accepted_margin_min=pl.col("owner_margin").min(), accepted_margin_mean=pl.col("owner_margin").mean(),
    )
    frame = universe.join(cand, on="s1", how="left").join(own, on="s1", how="left").join(acc, on="s1", how="left")
    count_cols = [x for x in FEATURES if x.endswith("_n") or "above" in x]
    other_cols = [x for x in FEATURES if x not in count_cols]
    frame = frame.with_columns(pl.col(count_cols).fill_null(0))
    return frame.with_columns(pl.col(other_cols).fill_null(-1.0)), accepted.select("s1", "a")


def evaluate(accepted, population, edges):
    tp = accepted.join(edges, on=["s1", "a"], how="semi").group_by("s1").agg(t=pl.len())
    pred = accepted.group_by("s1").agg(k=pl.len())
    per = population.join(tp, on="s1", how="left").join(pred, on="s1", how="left").with_columns(
        pl.col("t").fill_null(0), pl.col("k").fill_null(0)
    ).with_columns(
        f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.0)
        .when(pl.col("t") == 0).then(0.0)
        .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t")) + (pl.col("k") - pl.col("t"))))
    )
    row = dict(f05=per["f"].mean(), singleton_acc=per.filter(pl.col("card") == 0)["f"].mean(),
               precision=per["t"].sum() / max(1, per["k"].sum()), recall=per["t"].sum() / per["card"].sum(),
               pred_per_s1=per["k"].mean())
    for country in COUNTRIES:
        row[f"f05_{country}"] = per.filter(pl.col("country") == country)["f"].mean()
    return row, per


s1, aux, edges, split = load()
scores = pl.read_parquet(f"{OUT}/scored_pairs.parquet")
population = split.filter(pl.col("split") == "holdout").select(
    pl.col("source1_entity_id").alias("s1"), "card", "country"
).with_columns(part=pl.col("s1").map_elements(part_of, return_dtype=pl.Utf8))
frame, baseline = make_s1_features(scores, population)
frame = frame.with_columns(target=(pl.col("card") == 0).cast(pl.Int8))

A = frame.filter(pl.col("part") == "holdoutA").with_columns(
    fold=pl.col("s1").map_elements(lambda x: int(hashlib.sha1(x.encode()).hexdigest()[16:24], 16) % 5, return_dtype=pl.Int8)
)
X = A.select(FEATURES).to_numpy().astype(np.float32)
y = A["target"].to_numpy()
fold = A["fold"].to_numpy()
oof = np.zeros(A.height, np.float32)
rounds = []
for k in range(5):
    tr, va = fold != k, fold == k
    model = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), 1500, valid_sets=[lgb.Dataset(X[va], y[va])],
                      callbacks=[lgb.early_stopping(75, verbose=False)])
    oof[va] = model.predict(X[va], num_iteration=model.best_iteration)
    rounds.append(model.best_iteration)
    log(f"fold {k}: {model.best_iteration} trees")

A_pred = A.select("s1", "card", "country").with_columns(empty_p=pl.Series(oof))
popA = population.filter(pl.col("part") == "holdoutA")
baseA = baseline.join(popA.select("s1"), on="s1", how="semi")
rows = []
for threshold in np.arange(0.05, 0.951, 0.025):
    suppress = A_pred.filter(pl.col("empty_p") >= threshold).select("s1")
    result, _ = evaluate(baseA.join(suppress, on="s1", how="anti"), popA, edges)
    rows.append({"threshold": float(threshold), "suppressed": suppress.height, **result})
tuning = pl.DataFrame(rows).sort("f05", descending=True)
tuning.write_csv(f"{OUT}/s1_empty_tuning_holdoutA.csv")
best_threshold = tuning["threshold"][0]
log(f"best holdoutA threshold={best_threshold:.3f}, F0.5={tuning['f05'][0]:.6f}")

final = lgb.train(PARAMS, lgb.Dataset(X, y, feature_name=FEATURES), max(1, int(np.mean(rounds) * 1.1)))
final.save_model(f"{OUT}/lgbm_s1_empty.txt")
B = frame.filter(pl.col("part") == "holdoutB")
B = B.with_columns(empty_p=pl.Series(final.predict(B.select(FEATURES).to_numpy().astype(np.float32))))
popB = population.filter(pl.col("part") == "holdoutB")
baseB = baseline.join(popB.select("s1"), on="s1", how="semi")
suppressB = B.filter(pl.col("empty_p") >= best_threshold).select("s1")

base_result, _ = evaluate(baseB, popB, edges)
gate_result, per = evaluate(baseB.join(suppressB, on="s1", how="anti"), popB, edges)
results = pl.DataFrame([
    {"system": "M001 baseline", "threshold": None, "suppressed": 0, **base_result},
    {"system": "M001 + S1 empty gate", "threshold": best_threshold, "suppressed": suppressB.height, **gate_result},
])
results.write_csv(f"{OUT}/s1_empty_final_holdoutB.csv")
per.write_parquet(f"{OUT}/per_s1_empty_holdoutB.parquet")
print(tuning.head(10))
print(results)
log("done")
