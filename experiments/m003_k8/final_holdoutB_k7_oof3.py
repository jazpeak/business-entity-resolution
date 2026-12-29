"""Frozen holdoutB evaluation for the K5-on-OOF3 control."""
import hashlib
import json
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = "/path/to/Entity"
M1 = f"{ROOT}/experiments/m001_pipeline/artifacts"
OUT = f"{ROOT}/experiments/m003_k8/artifacts/k7_oof3"
BASEOUT = f"{ROOT}/experiments/m003_k8/artifacts"
sys.path.insert(0, f"{ROOT}/experiments/common")
from erdata import load, COUNTRIES  # noqa: E402

F = ["p", "ce_logit", "ce_prob", "ce_rank", "p_x_ce", "p_minus_ce"]

def add_fusion_features(x):
    x = x.with_columns(ce_prob=1/(1+(-pl.col("ce_logit")).exp()))
    return x.with_columns(p_x_ce=pl.col("p")*pl.col("ce_prob"),
                          p_minus_ce=pl.col("p")-pl.col("ce_prob"))

def winners(scores, score):
    ranked = scores.with_columns(r=pl.col(score).rank("ordinal", descending=True).over("a"))
    first = ranked.filter(pl.col("r") == 1)
    second = ranked.filter(pl.col("r") == 2).select("a", p2=score)
    return first.join(second, on="a", how="left").with_columns(pl.col("p2").fill_null(0.0))

def decode(w, score, tau, delta):
    return w.filter((pl.col(score) >= tau) & (pl.col(score)-pl.col("p2") >= delta)).select("s1", "a")

def metric(acc, pop, edges):
    tp = acc.join(edges, on=["s1", "a"], how="semi").group_by("s1").agg(t=pl.len())
    k = acc.group_by("s1").agg(k=pl.len())
    x = pop.join(tp, on="s1", how="left").join(k, on="s1", how="left").with_columns(
        pl.col("t").fill_null(0), pl.col("k").fill_null(0))
    x = x.with_columns(f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.)
        .when(pl.col("t") == 0).then(0.).otherwise(
        1.25*pl.col("t")/(1.25*pl.col("t")+.25*(pl.col("card")-pl.col("t"))+(pl.col("k")-pl.col("t")))))
    return {"f05": x["f"].mean(), "precision": x["t"].sum()/x["k"].sum(),
            "recall": x["t"].sum()/x["card"].sum(),
            "singleton_acc": x.filter(pl.col("card") == 0)["f"].mean(),
            **{f"f05_{c}": x.filter(pl.col("country") == c)["f"].mean() for c in COUNTRIES}}

s1, aux, edges, split = load()
pop = split.filter(pl.col("split") == "holdout").select(
    pl.col("source1_entity_id").alias("s1"), "card", "country").filter(
    pl.col("s1").map_elements(lambda x: int(hashlib.sha1(x.encode()).hexdigest()[8:16], 16) % 2 == 1,
                              return_dtype=pl.Boolean))
assert pop.height == 220319

# Score every holdoutB graph row by the mean of the three OOF3 fold models.
models = [lgb.Booster(model_file=f"{BASEOUT}/lgbm_oof3_train_not_{fold}.txt") for fold in ("A0", "A1a", "A1b")]
features = models[0].feature_name()
b_scores = []
for country in ("US", "India"):
    pairs = pl.read_parquet(f"{M1}/pairs__{country}.parquet",
        columns=["s1", "a", "part"] + features).filter(pl.col("part") == "holdoutB")
    x = pairs.select(features).to_numpy().astype(np.float32)
    pred = np.mean([m.predict(x, num_iteration=766).astype(np.float32) for m in models], axis=0, dtype=np.float32)
    b_scores.append(pairs.select("s1", "a").with_columns(p_b_oof3=pl.Series(pred)))
b_scores = pl.concat(b_scores)
assert b_scores.height == 4464707
b_scores.write_parquet(f"{OUT}/holdoutB_base_scores.parquet", compression="zstd")

original = pl.read_parquet(f"{M1}/scored_pairs.parquet").select("s1", "a", "p")
oof = pl.read_parquet(f"{BASEOUT}/oof3_probabilities.parquet", columns=["s1", "a", "p_new_oof3"])
base = original.join(oof, on=["s1", "a"], how="left").join(b_scores, on=["s1", "a"], how="left")
base = base.with_columns(pl.coalesce("p_b_oof3", "p_new_oof3", "p").alias("p")).drop("p_b_oof3", "p_new_oof3")

meta = pl.read_parquet(f"{OUT}/candidates.parquet", columns=["s1", "a", "ce_rank", "ce_part"])
ce = pl.read_parquet(f"{OUT}/ce_holdoutB.parquet").join(meta, on=["s1", "a"], validate="1:1")
ce = ce.join(base, on=["s1", "a"], validate="1:1")
assert ce.height == 1542233
ce = add_fusion_features(ce)

comp_meta = pl.read_parquet(f"{OUT}/dev_competitors_B.parquet",
    columns=["s1", "a", "ce_rank", "p_oof3"])
comp = pl.read_parquet(f"{OUT}/dev_competitors_B_scores.parquet").join(
    comp_meta, on=["s1", "a"], validate="1:1").rename({"p_oof3": "p"})
# competitor count validated from prepared artifact
comp = add_fusion_features(comp)

fusion = lgb.Booster(model_file=f"{OUT}/lgbm_fusion_A1a.txt")
ce = ce.with_columns(pf=pl.Series(fusion.predict(ce.select(F).to_numpy().astype(np.float32))))
comp = comp.with_columns(pf=pl.Series(fusion.predict(comp.select(F).to_numpy().astype(np.float32))))
fused = pl.concat([ce.select("s1", "a", "pf"), comp.select("s1", "a", "pf")])
assert fused.select("s1", "a").is_duplicated().sum() == 0
scores = base.join(fused, on=["s1", "a"], how="left").with_columns(pl.col("pf").fill_null(pl.col("p")))

with open(f"{OUT}/decoder.json") as f:
    decoder = json.load(f)
tau, delta = decoder["tau"], decoder["delta"]
accepted_m003 = decode(winners(scores, "pf"), "pf", tau, delta)
accepted_m001 = decode(winners(original, "p"), "p", .6, .3)
rows = [
    {"system": "M001", "tau": .6, "delta": .3, **metric(accepted_m001, pop, edges)},
    {"system": "M003 K7 OOF3", "tau": tau, "delta": delta, **metric(accepted_m003, pop, edges)},
]
result = pl.DataFrame(rows)
result.write_csv(f"{OUT}/final_holdoutB.csv")
accepted_m003.join(pop.select("s1"), on="s1", how="semi").write_parquet(
    f"{OUT}/matching_results_holdoutB.parquet", compression="zstd")
print(result)
