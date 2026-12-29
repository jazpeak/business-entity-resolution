"""Learn mDeBERTa/M001 fusion on A1a and tune decoding on disjoint A1b."""
import argparse, hashlib, sys
import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, COUNTRIES

F = ["p", "ce_logit", "ce_prob", "ce_rank", "p_x_ce", "p_minus_ce"]
PARAMS = dict(objective="binary", learning_rate=.03, num_leaves=63, min_data_in_leaf=200,
              feature_fraction=.9, lambda_l2=2, num_threads=48, verbose=-1, seed=29)

def winners(S):
    X = S.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
    b = X.filter(pl.col("r") == 1)
    q = X.filter(pl.col("r") == 2).select("a", p2="pf")
    return b.join(q, on="a", how="left").with_columns(pl.col("p2").fill_null(0.0))

def decode(W, tau, delta):
    return W.filter((pl.col("pf") >= tau) & (pl.col("pf") - pl.col("p2") >= delta)).select("s1", "a")

def evaluate(acc, pop, edges):
    tp = acc.join(edges, on=["s1", "a"], how="semi").group_by("s1").agg(t=pl.len())
    k = acc.group_by("s1").agg(k=pl.len())
    x = pop.join(tp, on="s1", how="left").join(k, on="s1", how="left").with_columns(pl.col("t").fill_null(0), pl.col("k").fill_null(0))
    x = x.with_columns(f=pl.when((pl.col("card")==0)&(pl.col("k")==0)).then(1.).when(pl.col("t")==0).then(0.).otherwise(
        1.25*pl.col("t")/(1.25*pl.col("t")+.25*(pl.col("card")-pl.col("t"))+(pl.col("k")-pl.col("t")))))
    return {"f05": x["f"].mean(), "precision": x["t"].sum()/max(1,x["k"].sum()), "recall": x["t"].sum()/x["card"].sum(),
            **{f"f05_{c}": x.filter(pl.col("country")==c)["f"].mean() for c in COUNTRIES}}

ap = argparse.ArgumentParser(); ap.add_argument("--ce", required=True); args = ap.parse_args()
s1, aux, edges, split = load()
pop = split.select(pl.col("source1_entity_id").alias("s1"), "card", "country", "split").with_columns(
    ce_part=pl.struct("s1", "split").map_elements(lambda z: z["split"] if z["split"] != "holdout" else
        ("holdoutB" if int(hashlib.sha1(z["s1"].encode()).hexdigest()[8:16],16)%2 else
         ["A0","A1a","A1b"][int(hashlib.sha1(z["s1"].encode()).hexdigest()[16:24],16)%3]), return_dtype=pl.Utf8))
base = pl.read_parquet("../m001_pipeline/artifacts/scored_pairs.parquet")
cmeta = pl.read_parquet("artifacts/ce_candidates.parquet", columns=["s1","a","ce_rank","ce_part"])
ce = pl.read_parquet(args.ce).join(cmeta, on=["s1","a"])
ce = ce.join(base.select("s1","a","p","label"), on=["s1","a"]).with_columns(
    ce_prob=1/(1+(-pl.col("ce_logit")).exp()), p_x_ce=pl.col("p")/(1+(-pl.col("ce_logit")).exp()),
    p_minus_ce=pl.col("p")-1/(1+(-pl.col("ce_logit")).exp()))
tr = ce.filter(pl.col("ce_part")=="A1a")
model = lgb.train(PARAMS, lgb.Dataset(tr.select(F).to_numpy().astype(np.float32),tr["label"].to_numpy(),feature_name=F),500)
model.save_model("artifacts/lgbm_fusion_A1a.txt")
ce = ce.with_columns(pf=pl.Series(model.predict(ce.select(F).to_numpy().astype(np.float32))))
# Non-CE and non-target competitor pairs retain calibrated M001 scores.
scores = base.select("s1","a","p").join(ce.select("s1","a","pf"),on=["s1","a"],how="left").with_columns(pl.col("pf").fill_null(pl.col("p")))
target = pop.filter(pl.col("ce_part")=="A1b"); rows=[]; W = winners(scores)
for tau in np.arange(.3,.81,.05):
  for delta in np.arange(.0,.41,.05): rows.append({"tau":tau,"delta":delta,**evaluate(decode(W,tau,delta),target,edges)})
out=pl.DataFrame(rows).sort("f05",descending=True); out.write_csv("artifacts/tuning_A1b.csv"); print(out.head(15))
