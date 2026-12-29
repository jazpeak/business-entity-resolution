"""Recompute B003 exact union curves (fixes operator-precedence bug in run_b004.py: `a | b <= r` parsed as `(a | b) <= r`)."""
import sys, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample, COUNTRIES, W
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220)
s1, aux, edges, split = load()
hold = stratified_sample(split, "holdout", 20000, seed=0)
H = pl.read_parquet("artifacts/pool_holdout.parquet", columns=["s1", "a", "label", "rank_name_norm", "rank_addr_raw", "rank_name_skel_native",
                                                                "rev_rank_name_norm", "rev_rank_addr_raw", "rev_rank_name_skel_native"])
def oracle(sel):
    per = (hold.select(pl.col("entity_id").alias("s1"), "country", "card").join(sel.group_by("s1").agg(n=pl.len(), t=pl.col("label").sum()), on="s1", how="left")
               .with_columns(pl.col("n").fill_null(0), pl.col("t").fill_null(0))
               .with_columns(f=pl.when(pl.col("card") == 0).then(1.0).otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t"))))))
    r = {}
    for c in COUNTRIES:
        pc = per.filter(pl.col("country") == c); r[f"cand_{c}"], r[f"oracle_{c}"] = pc["n"].mean(), pc["f"].mean()
    r["cand"] = sum(W[c] * r[f"cand_{c}"] for c in COUNTRIES); r["oracle"] = sum(W[c] * r[f"oracle_{c}"] for c in COUNTRIES)
    r["p95"], r["p99"], r["max"] = per["n"].quantile(0.95), per["n"].quantile(0.99), per["n"].max()
    return r
rows = []
rev_best = pl.min_horizontal(pl.col("rev_rank_name_norm"), pl.col("rev_rank_addr_raw"), pl.col("rev_rank_name_skel_native"))
for K in [3, 5, 7, 10, 20]:
    for r in [0, 1, 2, 3]:
        m = (pl.col("rank_name_norm") <= K) | (pl.col("rank_addr_raw") <= K) | (pl.col("rank_name_skel_native") <= 1) | (rev_best <= r)
        rows.append({"policy": f"fwd K{K} + rev top{r}", **oracle(H.filter(m))})
T = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(4)); T.write_csv("artifacts/b003_union_curves_fixed.csv")
print(T.select("policy", "cand", "p95", "p99", "max", "oracle", "cand_US", "oracle_US", "cand_India", "oracle_India"))
print("full pool (fwd K20 + rev top3) = re-ranker input:", oracle(H))
