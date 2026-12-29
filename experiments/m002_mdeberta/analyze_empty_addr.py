"""M002 holdoutB: detailed analysis of S2/S3 records with an EMPTY address (read-only, reproduces the frozen predictions).

Universe = true (S1, aux) edges of holdoutB S1 whose aux record has an empty address, plus every M002 prediction to a
holdoutB S1 whose aux has an empty address (for precision). Slices: name uniqueness, name similarity, number of competing
same-name candidates, owner rank, country, source, S1 cardinality, score distributions, failure stage.
"""
import hashlib, sys
import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, COUNTRIES  # noqa: E402
from b001_lib import v_norm  # noqa: E402

TAU, DELTA = 0.5, 0.4
F = ["p", "ce_logit", "ce_prob", "ce_rank", "p_x_ce", "p_minus_ce"]
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(230); pl.Config.set_fmt_str_lengths(60)

s1, aux, edges, split = load()
pop = (split.filter(pl.col("split") == "holdout").select(pl.col("source1_entity_id").alias("s1"), "card", "country")
            .filter(pl.col("s1").map_elements(lambda x: int(hashlib.sha1(x.encode()).hexdigest()[8:16], 16) % 2 == 1, return_dtype=pl.Boolean)))

# ---- reproduce frozen M002 scores / decisions (same code path as analyze_holdoutB.py)
base = pl.read_parquet("../m001_pipeline/artifacts/scored_pairs.parquet").select("s1", "a", "p")
meta = pl.read_parquet("artifacts/ce_candidates.parquet", columns=["s1", "a", "ce_rank"])
fusion = lgb.Booster(model_file="artifacts/lgbm_fusion_A1a.txt")
def fuse(df):
    df = df.join(meta, on=["s1", "a"]).join(base, on=["s1", "a"]).with_columns(ce_prob=1 / (1 + (-pl.col("ce_logit")).exp()))
    df = df.with_columns(p_x_ce=pl.col("p") * pl.col("ce_prob"), p_minus_ce=pl.col("p") - pl.col("ce_prob"))
    return df.with_columns(pf=pl.Series(fusion.predict(df.select(F).to_numpy().astype(np.float32))))
fused = pl.concat([fuse(pl.read_parquet("artifacts/ce_holdoutB.parquet")).select("s1", "a", "pf"),
                   fuse(pl.read_parquet("artifacts/ce_dev_competitors_B_scores.parquet")).select("s1", "a", "pf")]).unique(["s1", "a"])
S = base.join(fused, on=["s1", "a"], how="left").with_columns(in_ce=pl.col("pf").is_not_null(), pf=pl.col("pf").fill_null(pl.col("p")))
X = S.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"), n_cand_s1=pl.len().over("a"))
W = (X.filter(pl.col("r") == 1).join(X.filter(pl.col("r") == 2).select("a", p2="pf"), on="a", how="left")
      .with_columns(pl.col("p2").fill_null(0.0)))
acc = W.filter((pl.col("pf") >= TAU) & (pl.col("pf") - pl.col("p2") >= DELTA)).select("s1", "a")

# ---- aux / S1 attributes
A = aux.select(pl.col("entity_id").alias("a"), "src", "native", "empty_addr", n2="business_name")
S1n = s1.select(pl.col("entity_id").alias("s1"), "country", n1="business_name", a1="business_address") \
        .with_columns(nn1=pl.col("n1").map_elements(v_norm, return_dtype=pl.Utf8))
fan = S1n.group_by("country", "nn1").agg(same_name_s1=pl.len())
S1n = S1n.join(fan, on=["country", "nn1"])
feat = pl.concat([pl.read_parquet(f"../m001_pipeline/artifacts/pairs__{c}.parquet", columns=["s1", "a", "tr_tset", "nm_ratio"]) for c in COUNTRIES])
# competing candidates of the aux (across ALL S1) whose name is near-identical to the aux name
near = feat.filter(pl.col("tr_tset") >= 90).group_by("a").agg(near_name_cands=pl.len())

# ---- universe 1: true edges of holdoutB with empty aux address
T = (edges.join(pop, on="s1").join(A, on="a").filter(pl.col("empty_addr"))
          .join(S1n.select("s1", "n1", "a1", "same_name_s1"), on="s1")
          .join(feat, on=["s1", "a"], how="left")
          .join(near, on="a", how="left")
          .join(S.select("s1", "a", "pf", "in_ce"), on=["s1", "a"], how="left")
          .join(X.select("s1", "a", owner_rank="r", n_cand_s1="n_cand_s1"), on=["s1", "a"], how="left")
          .join(W.select("a", best_s1="s1", best_pf="pf", p2="p2"), on="a", how="left")
          .join(acc.with_columns(found=pl.lit(True)), on=["s1", "a"], how="left")
          .with_columns(pl.col("found").fill_null(False), pl.col("near_name_cands").fill_null(0))
          .with_columns(stage=pl.when(pl.col("found")).then(pl.lit("FOUND"))
                         .when(pl.col("pf").is_null()).then(pl.lit("missed: blocker never retrieved it"))
                         .when(~pl.col("in_ce")).then(pl.lit("missed: outside cross-encoder top-5"))
                         .when(pl.col("best_s1") != pl.col("s1")).then(pl.lit("missed: another S1 scored higher"))
                         .when(pl.col("pf") < TAU).then(pl.lit("missed: score below tau"))
                         .otherwise(pl.lit("missed: margin to 2nd S1 < delta")),
                         uniq=pl.when(pl.col("same_name_s1") == 1).then(pl.lit("a) name unique among S1"))
                         .when(pl.col("same_name_s1") <= 3).then(pl.lit("b) 2-3 S1 share the name")).otherwise(pl.lit("c) >3 S1 share the name")),
                         namesim=pl.when(pl.col("tr_tset").is_null()).then(pl.lit("(not a candidate)"))
                         .when(pl.col("tr_tset") >= 95).then(pl.lit("a) name >= 95")).when(pl.col("tr_tset") >= 85).then(pl.lit("b) name 85-95"))
                         .when(pl.col("tr_tset") >= 60).then(pl.lit("c) name 60-85")).otherwise(pl.lit("d) name < 60 (alias/domain)"))))

def rate(df, by):
    return (df.group_by(by).agg(true_edges=pl.len(), found=pl.col("found").sum())
              .with_columns(missed=pl.col("true_edges") - pl.col("found"), found_pct=pl.col("found") / pl.col("true_edges") * 100,
                            share_of_empty_misses_pct=(pl.col("true_edges") - pl.col("found")) / (T.height - T["found"].sum()) * 100)
              .sort(by))

n, f = T.height, T["found"].sum()
allT = edges.join(pop, on="s1").join(A, on="a")
print(f"holdoutB true edges: {allT.height:,}; with EMPTY aux address: {n:,} ({n/allT.height:.2%})")
print(f"  found {f:,} ({f/n:.1%}) | missed {n-f:,} ({(n-f)/n:.1%})   [non-empty address: found {allT.filter(~pl.col('empty_addr')).join(acc, on=['s1','a'], how='semi').height/allT.filter(~pl.col('empty_addr')).height:.1%}]")

# ---- universe 2: predictions with empty aux address (precision)
P = acc.join(pop.select("s1"), on="s1", how="semi").join(A, on="a").filter(pl.col("empty_addr")) \
       .join(edges.with_columns(ok=pl.lit(True)), on=["s1", "a"], how="left").with_columns(pl.col("ok").fill_null(False)) \
       .join(edges.select("a", true_owner="s1"), on="a", how="left")
print(f"predictions to holdoutB S1 with EMPTY aux address: {P.height:,}; correct {P['ok'].sum():,} (precision {P['ok'].mean():.2%}); "
      f"wrong {(~P['ok']).sum():,} = {P.filter(~pl.col('ok') & pl.col('true_owner').is_null()).height} to records with no owner, "
      f"{P.filter(~pl.col('ok') & pl.col('true_owner').is_not_null()).height} to records owned by another S1")

print("\n=== 1. outcome / failure stage ===")
print(T.group_by("stage").agg(n=pl.len()).with_columns(pct=pl.col("n") / n * 100).sort("n", descending=True))
print("\n=== 2. by NAME UNIQUENESS (how many S1 in the country share the owner's normalized name) ===")
print(rate(T, "uniq"))
print(T.group_by("uniq", "stage").len().sort("uniq", "len", descending=[False, True]))
print("\n=== 3. by name similarity aux vs owner (transliterated token-set) ===")
print(rate(T, "namesim"))
print("\n=== 4. by number of the aux's candidate S1 with a near-identical name (tr_tset >= 90) ===")
print(rate(T.with_columns(near_c=pl.col("near_name_cands").clip(0, 5)), "near_c"))
print("\n=== 5. uniqueness x similarity (found %) ===")
print(T.group_by("uniq", "namesim").agg(n=pl.len(), found_pct=pl.col("found").mean() * 100).sort("uniq", "namesim"))
print("\n=== 6. by country / source / S1 cardinality ===")
print(rate(T, "country")); print(rate(T, "src")); print(rate(T.with_columns(cb=pl.col("card").clip(1, 6)), "cb"))
print("\n=== 7. where the true owner ranks among the aux's candidate S1 (by fused score) ===")
print(T.with_columns(orank=pl.col("owner_rank").fill_null(99).clip(0, 4)).group_by("orank").agg(n=pl.len(), found=pl.col("found").sum()).sort("orank"))
print("\n=== 8. fused score of the true pair: found vs missed ===")
print(T.filter(pl.col("pf").is_not_null()).group_by("found").agg(pl.len(), pf_p10=pl.col("pf").quantile(0.1), pf_median=pl.col("pf").median(),
      pf_p90=pl.col("pf").quantile(0.9), margin_median=(pl.col("best_pf") - pl.col("p2")).median()))
print("\n=== 9. DIAGNOSTIC ONLY (tuning must use A1b): empty-address aux, accept best S1 if pf >= t (margin delta kept 0.4 / relaxed 0.2) ===")
E = W.join(A.filter(pl.col("empty_addr")).select("a"), on="a", how="semi").join(pop.select("s1"), on="s1", how="semi") \
     .join(edges.with_columns(ok=pl.lit(True)), on=["s1", "a"], how="left").with_columns(pl.col("ok").fill_null(False))
rows = []
for d in [0.4, 0.2]:
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        k = E.filter((pl.col("pf") >= t) & (pl.col("pf") - pl.col("p2") >= d))
        rows.append({"delta": d, "tau": t, "accepted": k.height, "correct": k["ok"].sum(), "wrong": k.height - k["ok"].sum(),
                     "recall_of_empty_true_edges_pct": k["ok"].sum() / n * 100})
print(pl.DataFrame(rows))
print("\n=== 10. examples ===")
cols = ["uniq", "pf", "best_pf", "n1", "n2", "a1"]
for st in ["missed: score below tau", "missed: another S1 scored higher", "missed: margin to 2nd S1 < delta", "missed: outside cross-encoder top-5"]:
    print(f"\n-- {st} (name unique) --"); print(T.filter((pl.col("stage") == st) & (pl.col("uniq").str.starts_with("a"))).sample(6, seed=1).select(cols))
print("\n-- another S1 scored higher: who won? --")
ex = T.filter(pl.col("stage") == "missed: another S1 scored higher").sample(8, seed=2).join(
    s1.select(pl.col("entity_id").alias("best_s1"), winner_name="business_name", winner_addr="business_address"), on="best_s1")
print(ex.select("n2", "n1", "a1", "winner_name", "winner_addr", "pf", "best_pf"))
T.write_parquet("artifacts/analysis/empty_addr_true_edges.parquet")
