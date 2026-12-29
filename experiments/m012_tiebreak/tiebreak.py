"""M012: contested-owner tie-breaker on top of the M011 ensemble.

Contested aux = its two best shortlist candidates both have M004 CE prob >= 0.9 (CE saturated, the France pattern), or both fused
scores >= 0.5 within 0.1. For the two candidates of a contested aux, a pairwise XGBoost decides which (if either) is the owner, from
address/number/name agreement and their difference to the rival candidate. Trained on A1a with out-of-sample inputs only (CE, K7,
M001 p, string/number features; NOT the fused score, which is in-sample on A1a). Its probability replaces the fused score of those
two candidates; decoder (tau, delta) re-tuned on A1b; holdoutB once.
"""
import hashlib, sys, time
import numpy as np
import polars as pl
import xgboost as xgb
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220)
T0 = time.time(); log = lambda m: print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)

s1, aux, edges, split = load()
def part_of(e, sp):
    if sp != "holdout": return sp
    if int(hashlib.sha1(e.encode()).hexdigest()[8:16], 16) % 2: return "holdoutB"
    return ["A0", "A1a", "A1b"][int(hashlib.sha1(e.encode()).hexdigest()[16:24], 16) % 3]
pop = split.select(pl.col("source1_entity_id").alias("s1"), "card", "country", "split")
pop = pop.with_columns(part=pl.Series([part_of(e, s) for e, s in zip(pop["s1"].to_list(), pop["split"].to_list())]))
base = pl.read_parquet("/path/to/Entity/experiments/m001_pipeline/artifacts/scored_pairs.parquet", columns=["s1", "a", "p"])
A1 = pl.read_parquet("artifacts/feat_A1.parquet"); HB = pl.read_parquet("artifacts/feat_holdoutB.parquet"); CM = pl.read_parquet("artifacts/feat_comp.parquet")
if "part" not in A1.columns: A1 = A1.join(pop.select("s1", "part"), on="s1")
EVAL_B = pl.concat([HB, CM], how="diagonal_relaxed").unique(["s1", "a"])

PAIRF = ["ce_prob", "k7_prob", "p", "score", "tr_tset", "nm_tset", "ad_tset", "street_tset", "city_in_aux", "idf_overlap_s1",
         "hn2_state", "hn2_eq", "hn2_in_other", "hn2_mindiff", "hn2_trunc", "nums2_shared", "nums2_only_s1", "nums2_only_aux",
         "s1_name_freq", "is_rev", "nce_logit"]
def contests(df):
    """top-2 shortlist candidates per aux by fused score; contested flag; pairwise features (own value + diff to rival)."""
    r = df.with_columns(rk=pl.col("pf").rank("ordinal", descending=True).over("a")).filter(pl.col("rk") <= 2)
    two = r.group_by("a").agg(n=pl.len(), ce_min=pl.col("ce_prob").min(), pf_min=pl.col("pf").min(), pf_max=pl.col("pf").max())
    cont = two.filter((pl.col("n") == 2) & ((pl.col("ce_min") >= 0.9) | ((pl.col("pf_min") >= 0.5) & (pl.col("pf_max") - pl.col("pf_min") < 0.1))))
    c = r.join(cont.select("a"), on="a", how="semi").select(["s1", "a", "rk", "pf"] + (["label"] if "label" in r.columns else []) + PAIRF)
    other = c.select(["a", "rk"] + PAIRF).with_columns(rk=3 - pl.col("rk")).rename({f: f"{f}_o" for f in PAIRF})
    c = c.join(other, on=["a", "rk"]).with_columns([(pl.col(f) - pl.col(f"{f}_o")).alias(f"{f}_d") for f in PAIRF])
    return c
FEAT = PAIRF + [f"{f}_d" for f in PAIRF]
CA = contests(A1).join(pop.select("s1", "part"), on="s1")
CB = contests(EVAL_B)
lab = lambda d: d.join(edges.with_columns(ok=pl.lit(1)), on=["s1", "a"], how="left").with_columns(y=pl.col("ok").fill_null(0))
CA, CB = lab(CA), lab(CB)
for name, d in [("A1", CA), ("holdoutB+comp", CB)]:
    g = d.group_by("a").agg(y=pl.col("y").sum(), top_is_owner=(pl.col("y") * (pl.col("rk") == 1)).sum())
    log(f"{name}: contested aux {g.height:,} | owner among the two {g['y'].mean():.1%} | fused top-1 is the owner {g['top_is_owner'].mean():.1%}")

tr = CA.filter(pl.col("part") == "A1a")
prm = dict(objective="binary:logistic", eval_metric="logloss", device="cuda", tree_method="hist", eta=0.05, max_depth=6, min_child_weight=20,
           subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0, seed=31)
bst = xgb.train(prm, xgb.DMatrix(tr.select(FEAT).to_numpy().astype(np.float32), label=tr["y"].to_numpy(), feature_names=FEAT), 400)
tb = lambda d: d.select("s1", "a").with_columns(tb=pl.Series(bst.inplace_predict(d.select(FEAT).to_numpy().astype(np.float32))))

# ---- decoding (same one-owner + margin decoder as M011) with and without the tie-breaker; tau/delta chosen on A1b
emptyset = aux.filter(pl.col("empty_addr")).select(pl.col("entity_id").alias("a"))
def scored(df, tbdf, mix):
    x = base.join(df.select("s1", "a", "pf"), on=["s1", "a"], how="left").with_columns(pl.col("pf").fill_null(pl.col("p")))
    if tbdf is not None:
        x = x.join(tbdf, on=["s1", "a"], how="left").with_columns(pf=pl.when(pl.col("tb").is_not_null()).then(mix * pl.col("tb") + (1 - mix) * pl.col("pf")).otherwise(pl.col("pf"))).drop("tb")
    X = x.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
    return X.filter(pl.col("r") == 1).join(X.filter(pl.col("r") == 2).select("a", p2="pf"), on="a", how="left").with_columns(pl.col("p2").fill_null(0.0))
def f05(W, target, tau, delta):
    acc = W.filter((pl.col("pf") >= tau) & (pl.col("pf") - pl.col("p2") >= delta)).select("s1", "a").join(target.select("s1"), on="s1", how="semi")
    per = (target.join(acc.join(edges, on=["s1", "a"], how="semi").group_by("s1").agg(t=pl.len()), on="s1", how="left")
                 .join(acc.group_by("s1").agg(k=pl.len()), on="s1", how="left").with_columns(pl.col("t").fill_null(0), pl.col("k").fill_null(0)))
    f = per.with_columns(f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.0).when(pl.col("t") == 0).then(0.0)
         .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t")) + (pl.col("k") - pl.col("t")))))
    return f["f"].mean(), acc.height
tA = pop.filter(pl.col("part") == "A1b"); tB = pop.filter(pl.col("part") == "holdoutB")
grid = [(round(t, 2), round(d, 2)) for t in [0.6, 0.65, 0.7, 0.75, 0.8] for d in [0.0, 0.05, 0.1, 0.15, 0.2]]
rows = []
A1b_pairs = A1.filter(pl.col("part") == "A1b")
for name, mix in [("M011 ensemble (no tie-breaker)", None), ("tie-breaker, blend 0.5", 0.5), ("tie-breaker, replace", 1.0)]:
    WA = scored(A1b_pairs, None if mix is None else tb(CA.filter(pl.col("part") == "A1b")), mix)
    best = max(grid, key=lambda g: f05(WA, tA, *g)[0]); fa = f05(WA, tA, *best)[0]
    WB = scored(EVAL_B, None if mix is None else tb(CB), mix)
    fb, npred = f05(WB, tB, *best)
    rows.append({"variant": name, "tau": best[0], "delta": best[1], "A1b_f05": round(fa, 5), "holdoutB_f05": round(fb, 5), "holdoutB_pred": npred})
    log(f"{name}: A1b {fa:.5f} | holdoutB {fb:.5f} (tau {best[0]}, delta {best[1]})")
R = pl.DataFrame(rows); print(R); R.write_csv("artifacts/results_tiebreak.csv"); bst.save_model("artifacts/tiebreak.json")
g = bst.get_score(importance_type="gain"); tot = sum(g.values())
print(pl.DataFrame({"feature": list(g), "gain_pct": [v / tot * 100 for v in g.values()]}).sort("gain_pct", descending=True).head(15))
