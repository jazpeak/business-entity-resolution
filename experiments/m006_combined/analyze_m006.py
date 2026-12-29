"""M006 holdoutB validation analysis + comparison with M002's errors (read-only on all frozen artifacts)."""
import hashlib, sys
import numpy as np
import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, COUNTRIES  # noqa: E402
from b001_lib import v_norm  # noqa: E402

M1 = "/path/to/Entity/experiments/m001_pipeline/artifacts"
M2A = "/path/to/Entity/experiments/m002_mdeberta/artifacts/analysis"
M4 = "/path/to/Entity/experiments/m004_missing_tag/artifacts"
pl.Config.set_tbl_rows(50); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(230); pl.Config.set_fmt_str_lengths(55)

s1, aux, edges, split = load()
pop = (split.filter(pl.col("split") == "holdout").select(pl.col("source1_entity_id").alias("s1"), "card", "country")
            .filter(pl.col("s1").map_elements(lambda x: int(hashlib.sha1(x.encode()).hexdigest()[8:16], 16) % 2 == 1, return_dtype=pl.Boolean)))
S = pl.read_parquet("artifacts/holdoutB_scores_V5.parquet")
ch = pl.read_csv("artifacts/chosen_V5.csv").row(0, named=True); TAU, DELTA = ch["tau"], ch["delta"]
ce_pairs = pl.concat([pl.read_parquet(f"{M4}/ce_holdoutB.parquet", columns=["s1", "a"]),
                      pl.read_parquet(f"{M4}/ce_dev_competitors_B_scores.parquet", columns=["s1", "a"])]).unique().with_columns(in_ce=pl.lit(True))
S = S.join(ce_pairs, on=["s1", "a"], how="left").with_columns(pl.col("in_ce").fill_null(False))
X = S.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
W = X.filter(pl.col("r") == 1).join(X.filter(pl.col("r") == 2).select("a", p2="pf"), on="a", how="left").with_columns(pl.col("p2").fill_null(0.0))
acc = W.filter((pl.col("pf") >= TAU) & (pl.col("pf") - pl.col("p2") >= DELTA)).select("s1", "a")

Pb = acc.join(pop.select("s1"), on="s1", how="semi")
tp = Pb.join(edges, on=["s1", "a"], how="semi")
per = (pop.join(tp.group_by("s1").agg(t=pl.len()), on="s1", how="left").join(Pb.group_by("s1").agg(k=pl.len()), on="s1", how="left")
          .with_columns(pl.col("t").fill_null(0), pl.col("k").fill_null(0))
          .with_columns(f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.0).when(pl.col("t") == 0).then(0.0)
                         .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t")) + (pl.col("k") - pl.col("t"))))))
print(f"M006 holdoutB macro F0.5 = {per['f'].mean():.5f} (tau {TAU}, delta {DELTA}); M002 = 0.98568")

A = aux.select(pl.col("entity_id").alias("a"), "src", "native", "empty_addr", n2="business_name", a2="business_address")
T1 = s1.select(pl.col("entity_id").alias("s1"), n1="business_name", a1="business_address")
true_e = edges.join(pop.select("s1"), on="s1", how="semi")
FN = (true_e.join(Pb, on=["s1", "a"], how="anti").join(S.select("s1", "a", "pf", "in_ce"), on=["s1", "a"], how="left")
            .join(W.select("a", best_s1="s1", best_pf="pf", p2="p2"), on="a", how="left")
            .with_columns(stage=pl.when(pl.col("pf").is_null()).then(pl.lit("FN1 blocker miss"))
                               .when(~pl.col("in_ce")).then(pl.lit("FN2 outside cross-encoder top-5"))
                               .when(pl.col("best_s1") != pl.col("s1")).then(pl.lit("FN5 another S1 scored higher"))
                               .when(pl.col("pf") < TAU).then(pl.lit("FN3 score below tau"))
                               .otherwise(pl.lit("FN4 margin to 2nd S1 < delta")))
            .join(pop.select("s1", "country", "card"), on="s1").join(A, on="a").join(T1, on="s1"))
FP = (Pb.join(edges, on=["s1", "a"], how="anti").join(edges.select("a", true_owner="s1"), on="a", how="left")
        .join(S.select("s1", "a", "pf"), on=["s1", "a"], how="left")
        .with_columns(stage=pl.when(pl.col("true_owner").is_null()).then(pl.lit("FP1 aux belongs to no S1")).otherwise(pl.lit("FP2 aux belongs to another S1")))
        .join(pop.select("s1", "country", "card"), on="s1").join(A, on="a").join(T1, on="s1"))
print(f"\ntrue edges {true_e.height:,} | predicted {Pb.height:,} | FN {FN.height:,} ({FN.height/true_e.height:.2%}) | FP {FP.height:,} ({FP.height/Pb.height:.2%})")

# ---- comparison with M002
fn2 = pl.read_parquet(f"{M2A}/fn_holdoutB.parquet").select("s1", "a", m002_stage="stage")
fp2 = pl.read_parquet(f"{M2A}/fp_holdoutB.parquet").select("s1", "a", m002_stage="stage")
print("\n=== vs M002: which errors were fixed, which are new ===")
print(f"missed matches: M002 {fn2.height:,} -> M006 {FN.height:,} | fixed by M006 {fn2.join(FN, on=['s1','a'], how='anti').height:,} | "
      f"newly missed {FN.join(fn2, on=['s1','a'], how='anti').height:,}")
print(f"false matches:  M002 {fp2.height:,} -> M006 {FP.height:,} | removed by M006 {fp2.join(FP, on=['s1','a'], how='anti').height:,} | "
      f"new false matches {FP.join(fp2, on=['s1','a'], how='anti').height:,}")
print(fn2.join(FN.select("s1", "a", m006_stage="stage"), on=["s1", "a"], how="left").with_columns(pl.col("m006_stage").fill_null("FIXED (now found)"))
         .group_by("m002_stage", "m006_stage").len().sort("m002_stage", "len", descending=[False, True]))
print(fp2.join(FP.select("s1", "a", still=pl.lit(True)), on=["s1", "a"], how="left").group_by("m002_stage").agg(
    m002=pl.len(), still_false=pl.col("still").sum()).with_columns(removed=pl.col("m002") - pl.col("still_false")))

# ---- stages, loss attribution, gains-if-fixed
def f05_of(df):
    return df.with_columns(f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.0).when(pl.col("t") == 0).then(0.0)
        .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t")) + (pl.col("k") - pl.col("t")))))["f"].mean()
base = per["f"].mean()
def gain_fn(mask):
    d = FN.filter(mask).group_by("s1").agg(d=pl.len())
    return f05_of(per.join(d, on="s1", how="left").with_columns(pl.col("d").fill_null(0)).with_columns(t=pl.col("t") + pl.col("d"), k=pl.col("k") + pl.col("d"))) - base
def gain_fp(mask):
    d = FP.filter(mask).group_by("s1").agg(d=pl.len())
    return f05_of(per.join(d, on="s1", how="left").with_columns(pl.col("d").fill_null(0)).with_columns(k=pl.col("k") - pl.col("d"))) - base
print("\n=== missed matches by stage (gain if that group were fixed) ===")
print(pl.DataFrame([{"stage": st, "n": FN.filter(pl.col("stage") == st).height, "gain_if_fixed": gain_fn(pl.col("stage") == st)}
                    for st in sorted(FN["stage"].unique().to_list())]).with_columns(pct_of_FN=pl.col("n") / FN.height * 100))
print("\n=== false matches by type ===")
print(pl.DataFrame([{"type": st, "n": FP.filter(pl.col("stage") == st).height, "gain_if_fixed": gain_fp(pl.col("stage") == st)}
                    for st in sorted(FP["stage"].unique().to_list())]))
print(f"\nall FN fixed: +{gain_fn(pl.lit(True)):.4f} | all FP fixed: +{gain_fp(pl.lit(True)):.4f} | FN with empty address: +{gain_fn(pl.col('empty_addr')):.4f} "
      f"| FN with address: +{gain_fn(~pl.col('empty_addr')):.4f}")

# ---- slices
feat = pl.concat([pl.read_parquet(f"{M1}/pairs__{c}.parquet", columns=["s1", "a", "part", "tr_tset", "ad_tset", "num_state"]).filter(pl.col("part") == "holdoutB") for c in COUNTRIES])
S1n = s1.select(pl.col("entity_id").alias("s1"), "country", "business_name").with_columns(nn=pl.col("business_name").map_elements(v_norm, return_dtype=pl.Utf8))
fan = S1n.group_by("country", "nn").agg(same=pl.len())
TE = (true_e.join(pop.select("s1", "country", "card"), on="s1").join(A, on="a").join(feat.drop("part"), on=["s1", "a"], how="left")
            .join(S1n.join(fan, on=["country", "nn"]).select("s1", "same"), on="s1")
            .join(FN.select("s1", "a", missed=pl.lit(True)), on=["s1", "a"], how="left").with_columns(pl.col("missed").fill_null(False))
            .with_columns(name_sim=pl.when(pl.col("tr_tset").is_null()).then(pl.lit("no candidate")).when(pl.col("tr_tset") >= 90).then(pl.lit(">=90"))
                            .when(pl.col("tr_tset") >= 70).then(pl.lit("70-90")).when(pl.col("tr_tset") >= 50).then(pl.lit("50-70")).otherwise(pl.lit("<50 alias")),
                          number=pl.col("num_state").replace_strict({0: "conflict", 1: "equal", 2: "missing"}, default="no candidate"),
                          name_unique=pl.when(pl.col("same") == 1).then(pl.lit("unique")).when(pl.col("same") <= 3).then(pl.lit("2-3 share")).otherwise(pl.lit(">3 share")),
                          cb=pl.col("card").clip(1, 6)))
def sl(col, df=TE):
    return (df.group_by(col).agg(true_edges=pl.len(), missed=pl.col("missed").sum())
              .with_columns(found_pct=(1 - pl.col("missed") / pl.col("true_edges")) * 100, share_of_FN=pl.col("missed") / FN.height * 100).sort(col))
for c in ["country", "src", "native", "empty_addr", "name_sim", "number", "cb"]:
    print(f"\n--- by {c} ---"); print(sl(c))
print("\n--- empty-address records by name uniqueness ---"); print(sl("name_unique", TE.filter(pl.col("empty_addr"))))
print("\n--- macro F0.5 by true cardinality / country ---")
print(per.with_columns(cb=pl.col("card").clip(0, 6)).group_by("cb").agg(s1=pl.len(), f05=pl.col("f").mean()).sort("cb"))
print(per.group_by("country").agg(s1=pl.len(), f05=pl.col("f").mean()))
FPx = FP.join(feat.drop("part"), on=["s1", "a"], how="left").with_columns(number=pl.col("num_state").replace_strict({0: "conflict", 1: "equal", 2: "missing"}, default="?"))
print("\n--- false matches by house-number state ---"); print(FPx.group_by("number").len().with_columns(pct=pl.col("len") / FPx.height * 100).sort("len", descending=True))
print(FPx.group_by("empty_addr").len())

# ---- examples
cols = ["pf", "country", "n1", "n2", "a1", "a2"]
for st in sorted(FN["stage"].unique().to_list()):
    d = FN.filter((pl.col("stage") == st) & ~pl.col("empty_addr"))
    print(f"\n### {st} (records WITH an address): examples"); print(d.sample(min(6, d.height), seed=4).select(cols))
for st in sorted(FP["stage"].unique().to_list()):
    d = FP.filter(pl.col("stage") == st); print(f"\n### {st}: examples"); print(d.sample(min(6, d.height), seed=4).select(cols))
FN.write_parquet("artifacts/fn_holdoutB_m006.parquet"); FP.write_parquet("artifacts/fp_holdoutB_m006.parquet"); per.write_parquet("artifacts/per_s1_holdoutB_m006.parquet")
