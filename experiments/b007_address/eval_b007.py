"""B007 evaluation: exact holdout oracle curves, swapping the address view (each change tested separately) and adding the
number-key stream. All other streams fixed: name_norm forward K, native skeleton forward k1, reverse top-r on name_norm,
native skeleton and the address view in question."""
import os, sys, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample, COUNTRIES, W

B002 = "/path/to/Entity/experiments/b002_combined/artifacts_n20000"
B003 = "/path/to/Entity/experiments/b003_reverse_all/artifacts"
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(240); pl.Config.set_fmt_str_lengths(60)
s1, aux, edges, split = load()
hold = stratified_sample(split, "holdout", 20000, seed=0)
ids = hold.select(pl.col("entity_id").alias("s1"))
truth = edges.join(ids, on="s1")

def fwd(view):
    base = B002 if view in ("name_norm", "addr_raw", "name_skel_native") else "artifacts"
    fs = [f"{base}/fwd__{view}__{c}__{s}.parquet" for c in COUNTRIES for s in ["S2", "S3"]]
    return pl.concat([pl.read_parquet(f).select("s1", "a", "rank") for f in fs if os.path.exists(f)]).join(ids, on="s1", how="semi")

def rev(view):
    base = B003 if view in ("name_norm", "addr_raw", "name_skel_native") else "artifacts"
    fs = [f"{base}/rev__{view}__{c}.parquet" for c in COUNTRIES]
    return pl.concat([pl.read_parquet(f).select("s1", "a", "rank") for f in fs if os.path.exists(f)]).join(ids, on="s1", how="semi")

VIEWS = ["addr_raw", "addr_abbr", "addr_numboost", "addr_abbr_numboost", "addr_numkey"]
FW = {v: fwd(v) for v in VIEWS + ["name_norm", "name_skel_native"]}
RV = {v: rev(v) for v in VIEWS + ["name_norm", "name_skel_native"]}

def oracle(label, fparts, rparts):
    C = pl.concat([FW[v].filter(pl.col("rank") <= k).select("s1", "a") for v, k in fparts.items() if k > 0]
                  + [RV[v].filter(pl.col("rank") <= k).select("s1", "a") for v, k in rparts.items() if k > 0]).unique()
    per = (hold.select(pl.col("entity_id").alias("s1"), "country", "card")
               .join(C.group_by("s1").agg(n=pl.len()), on="s1", how="left")
               .join(truth.join(C, on=["s1", "a"], how="semi").group_by("s1").agg(t=pl.len()), on="s1", how="left")
               .with_columns(pl.col("n").fill_null(0), pl.col("t").fill_null(0))
               .with_columns(f=pl.when(pl.col("card") == 0).then(1.0)
                                .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t"))))))
    r = {"variant": label}
    for c in COUNTRIES:
        pc = per.filter(pl.col("country") == c)
        r[f"cand_{c}"], r[f"oracle_{c}"] = pc["n"].mean(), pc["f"].mean()
    r["cand"] = sum(W[c] * r[f"cand_{c}"] for c in COUNTRIES); r["oracle"] = sum(W[c] * r[f"oracle_{c}"] for c in COUNTRIES)
    r["cand_p99"] = per["n"].quantile(0.99); r["cand_max"] = per["n"].max()
    return r

rows = []
for K, R in [(3, 1), (5, 2), (7, 2), (10, 2)]:
    for av in ["addr_raw", "addr_abbr", "addr_numboost", "addr_abbr_numboost"]:
        rows.append(oracle(f"K{K} rev{R} | address={av}", {"name_norm": K, av: K, "name_skel_native": 1},
                           {"name_norm": R, av: R, "name_skel_native": R}))
    for av in ["addr_raw", "addr_abbr_numboost"]:
        for kk in [2, 5]:
            rows.append(oracle(f"K{K} rev{R} | address={av} + numkey K{kk} rev1",
                               {"name_norm": K, av: K, "name_skel_native": 1, "addr_numkey": kk},
                               {"name_norm": R, av: R, "name_skel_native": R, "addr_numkey": 1}))
T = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(4))
T.write_csv("artifacts/b007_results.csv")
print(T.select("variant", "cand", "oracle", "cand_US", "oracle_US", "cand_India", "oracle_India", "cand_p99", "cand_max"))
