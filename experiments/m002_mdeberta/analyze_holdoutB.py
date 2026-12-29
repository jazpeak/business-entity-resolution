"""M002 holdoutB error analysis (read-only: reproduces final_holdoutB.py predictions without overwriting any frozen artifact).

For every holdoutB S1 it compares predicted vs true matches and attributes each error to the stage that lost it:
  False negatives (true match not predicted):
    FN1 blocker_miss      true aux not in the M001 candidate set
    FN2 shortlist_miss    in candidates but not in the cross-encoder top-5 (scored by M001 p only)
    FN3 low_score         best owner is this S1 but fused score < tau
    FN4 margin_reject     best owner is this S1, score >= tau, but another S1 within delta
    FN5 owner_stolen      the aux's best-scoring S1 is a different S1
  False positives (predicted aux that is not a true match of this S1):
    FP1 unmatched_aux     the aux belongs to no S1 at all (a look-alike with no owner)
    FP2 other_owner       the aux truly belongs to a different S1
Writes artifacts/analysis/*.parquet and prints tables + examples.
"""
import hashlib, os, re, sys
import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, COUNTRIES  # noqa: E402

TAU, DELTA = 0.5, 0.4
F = ["p", "ce_logit", "ce_prob", "ce_rank", "p_x_ce", "p_minus_ce"]
OUT = "artifacts/analysis"; os.makedirs(OUT, exist_ok=True)
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(70)

s1, aux, edges, split = load()
pop = (split.filter(pl.col("split") == "holdout").select(pl.col("source1_entity_id").alias("s1"), "card", "country")
            .filter(pl.col("s1").map_elements(lambda x: int(hashlib.sha1(x.encode()).hexdigest()[8:16], 16) % 2 == 1, return_dtype=pl.Boolean)))

# ---- reproduce final_holdoutB.py scores exactly
base = pl.read_parquet("../m001_pipeline/artifacts/scored_pairs.parquet").select("s1", "a", "p")
meta = pl.read_parquet("artifacts/ce_candidates.parquet", columns=["s1", "a", "ce_rank"])
fusion = lgb.Booster(model_file="artifacts/lgbm_fusion_A1a.txt")
def fuse(df):
    df = df.join(meta, on=["s1", "a"]).join(base, on=["s1", "a"]).with_columns(
        ce_prob=1 / (1 + (-pl.col("ce_logit")).exp()))
    df = df.with_columns(p_x_ce=pl.col("p") * pl.col("ce_prob"), p_minus_ce=pl.col("p") - pl.col("ce_prob"))
    return df.with_columns(pf=pl.Series(fusion.predict(df.select(F).to_numpy().astype(np.float32))))
ce = fuse(pl.read_parquet("artifacts/ce_holdoutB.parquet"))
comp = fuse(pl.read_parquet("artifacts/ce_dev_competitors_B_scores.parquet"))
fused = pl.concat([ce.select("s1", "a", "pf", "ce_prob", "ce_rank"), comp.select("s1", "a", "pf", "ce_prob", "ce_rank")]).unique(["s1", "a"])
S = base.join(fused, on=["s1", "a"], how="left").with_columns(in_ce=pl.col("pf").is_not_null(), pf=pl.col("pf").fill_null(pl.col("p")))
X = S.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
W = X.filter(pl.col("r") == 1).join(X.filter(pl.col("r") == 2).select("a", p2="pf", s1_2nd="s1"), on="a", how="left") \
     .with_columns(pl.col("p2").fill_null(0.0))
acc = W.filter((pl.col("pf") >= TAU) & (pl.col("pf") - pl.col("p2") >= DELTA)).select("s1", "a")

# ---- per-S1 metric (must reproduce 0.98568)
Pb = acc.join(pop.select("s1"), on="s1", how="semi")
tp = Pb.join(edges, on=["s1", "a"], how="semi")
per = (pop.join(tp.group_by("s1").agg(t=pl.len()), on="s1", how="left").join(Pb.group_by("s1").agg(k=pl.len()), on="s1", how="left")
          .with_columns(pl.col("t").fill_null(0), pl.col("k").fill_null(0))
          .with_columns(f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.0).when(pl.col("t") == 0).then(0.0)
                         .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t")) + (pl.col("k") - pl.col("t"))))))
print(f"reproduced holdoutB macro F0.5 = {per['f'].mean():.6f} (frozen: 0.985680)")
per = per.with_columns(loss=1 - pl.col("f"), fn=pl.col("card") - pl.col("t"), fp=pl.col("k") - pl.col("t"))

# ---- error rows with stage attribution
A = aux.select(pl.col("entity_id").alias("a"), "src", "native", "empty_addr", n2="business_name", a2="business_address")
owner = edges.select("a", true_owner="s1")
true_e = edges.join(pop.select("s1"), on="s1", how="semi")
cand = S.select("s1", "a", "p", "pf", "in_ce")
FN = (true_e.join(Pb, on=["s1", "a"], how="anti")
            .join(cand, on=["s1", "a"], how="left")
            .join(W.select("a", best_s1="s1", best_pf="pf", p2="p2"), on="a", how="left")
            .with_columns(stage=pl.when(pl.col("pf").is_null()).then(pl.lit("FN1 blocker_miss"))
                               .when(~pl.col("in_ce")).then(pl.lit("FN2 shortlist_miss (not in CE top-5)"))
                               .when(pl.col("best_s1") != pl.col("s1")).then(pl.lit("FN5 owner_stolen (other S1 scored higher)"))
                               .when(pl.col("pf") < TAU).then(pl.lit("FN3 low_score (< tau)"))
                               .otherwise(pl.lit("FN4 margin_reject (2nd S1 within delta)"))))
FP = (Pb.join(edges, on=["s1", "a"], how="anti").join(owner, on="a", how="left")
        .join(cand, on=["s1", "a"], how="left")
        .with_columns(stage=pl.when(pl.col("true_owner").is_null()).then(pl.lit("FP1 unmatched_aux (belongs to no S1)"))
                           .otherwise(pl.lit("FP2 other_owner (belongs to another S1)"))))
meta1 = pop.select("s1", "country", "card")
T1 = s1.select(pl.col("entity_id").alias("s1"), n1="business_name", a1="business_address")
FN = FN.join(meta1, on="s1").join(A, on="a").join(T1, on="s1")
FP = FP.join(meta1, on="s1").join(A, on="a").join(T1, on="s1")
FN.write_parquet(f"{OUT}/fn_holdoutB.parquet"); FP.write_parquet(f"{OUT}/fp_holdoutB.parquet"); per.write_parquet(f"{OUT}/per_s1_holdoutB.parquet")

n_true, n_pred = true_e.height, Pb.height
print(f"\ntrue edges {n_true:,} | predicted {n_pred:,} | TP {tp.height:,} | FN {FN.height:,} ({FN.height/n_true:.2%}) | FP {FP.height:,} ({FP.height/n_pred:.2%})")
print("\n=== False negatives by stage ===")
print(FN.group_by("stage").agg(n=pl.len()).with_columns(pct_of_FN=pl.col("n") / FN.height * 100, pct_of_true=pl.col("n") / n_true * 100).sort("stage"))
print("\n=== False positives by type ===")
print(FP.group_by("stage").agg(n=pl.len()).with_columns(pct_of_FP=pl.col("n") / FP.height * 100).sort("stage"))

# ---- where is the F0.5 lost? (loss = 1 - f per S1, summed)
per = per.with_columns(kind=pl.when(pl.col("loss") == 0).then(pl.lit("perfect"))
                           .when((pl.col("card") == 0)).then(pl.lit("singleton given a match (FP)"))
                           .when(pl.col("t") == 0).then(pl.lit("no true match found (t=0)"))
                           .when((pl.col("fp") > 0) & (pl.col("fn") > 0)).then(pl.lit("both FP and FN"))
                           .when(pl.col("fp") > 0).then(pl.lit("FP only")).otherwise(pl.lit("FN only")))
tot = per["loss"].sum()
print(f"\n=== Where macro F0.5 is lost (total loss {tot:.1f} over {per.height:,} S1 = {tot/per.height:.4f}) ===")
print(per.group_by("kind").agg(s1=pl.len(), loss_sum=pl.col("loss").sum()).with_columns(
    share_of_loss=pl.col("loss_sum") / tot * 100, f05_points=pl.col("loss_sum") / per.height).sort("loss_sum", descending=True))
print(per.with_columns(cb=pl.col("card").clip(0, 6)).group_by("cb").agg(s1=pl.len(), f05=pl.col("f").mean(), loss_sum=pl.col("loss").sum())
         .with_columns(share_of_loss=pl.col("loss_sum") / tot * 100).sort("cb"))
print(per.group_by("country").agg(s1=pl.len(), f05=pl.col("f").mean(), loss_sum=pl.col("loss").sum()).with_columns(share_of_loss=pl.col("loss_sum") / tot * 100))

# ---- slices: which kinds of records fail
feat = pl.concat([pl.read_parquet(f"../m001_pipeline/artifacts/pairs__{c}.parquet", columns=["s1", "a", "part", "label", "nm_tset", "tr_tset", "ad_tset", "num_state", "score"])
                  .filter(pl.col("part") == "holdoutB") for c in COUNTRIES])
TE = (true_e.join(meta1, on="s1").join(A, on="a").join(feat.select("s1", "a", "nm_tset", "tr_tset", "ad_tset", "num_state", "score"), on=["s1", "a"], how="left")
            .join(FN.select("s1", "a", "stage"), on=["s1", "a"], how="left")
            .with_columns(missed=pl.col("stage").is_not_null(),
                          name_sim=pl.when(pl.col("tr_tset").is_null()).then(pl.lit("no candidate"))
                                    .when(pl.col("tr_tset") >= 90).then(pl.lit("name >=90")).when(pl.col("tr_tset") >= 70).then(pl.lit("name 70-90"))
                                    .when(pl.col("tr_tset") >= 50).then(pl.lit("name 50-70")).otherwise(pl.lit("name <50 (alias/domain)")),
                          addr_sim=pl.when(pl.col("ad_tset").is_null()).then(pl.lit("no candidate")).when(pl.col("empty_addr")).then(pl.lit("aux addr empty"))
                                    .when(pl.col("ad_tset") >= 80).then(pl.lit("addr >=80")).when(pl.col("ad_tset") >= 50).then(pl.lit("addr 50-80")).otherwise(pl.lit("addr <50")),
                          number=pl.col("num_state").replace_strict({0: "number conflict", 1: "number equal", 2: "number missing"}, default="no candidate"),
                          domain=pl.col("n2").str.contains(r"^\S+\.(com|in|net|org|co|biz|info|fr)$")))
def slice_(col):
    return (TE.group_by(col).agg(true_edges=pl.len(), missed=pl.col("missed").sum())
              .with_columns(miss_rate_pct=pl.col("missed") / pl.col("true_edges") * 100, share_of_all_FN_pct=pl.col("missed") / FN.height * 100)
              .sort("missed", descending=True))
for col in ["country", "src", "native", "empty_addr", "domain", "name_sim", "addr_sim", "number"]:
    print(f"\n--- recall by {col} ---"); print(slice_(col))
print("\n--- FN stage x name/address similarity (counts) ---")
print(TE.filter(pl.col("missed")).group_by("stage", "name_sim", "addr_sim").len().sort("len", descending=True).head(20))

FPx = FP.join(feat.select("s1", "a", "tr_tset", "ad_tset", "num_state", "score"), on=["s1", "a"], how="left").with_columns(
    number=pl.col("num_state").replace_strict({0: "number conflict", 1: "number equal", 2: "number missing"}, default="?"),
    singleton=pl.col("card") == 0)
print("\n--- false positives by country / singleton / number state ---")
print(FPx.group_by("country", "singleton", "stage").len().sort("len", descending=True))
print(FPx.group_by("number").len().with_columns(pct=pl.col("len") / FPx.height * 100).sort("len", descending=True))
print(FPx.select(pl.col("tr_tset").median().alias("name_tset_median"), pl.col("ad_tset").median().alias("addr_tset_median")))

# ---- examples
cols = ["country", "card", "n1", "n2", "a1", "a2"]
for st in FN["stage"].unique().sort().to_list():
    print(f"\n### {st}: examples"); print(FN.filter(pl.col("stage") == st).sample(min(8, FN.filter(pl.col("stage") == st).height), seed=3).select(["pf"] + cols))
for st in FP["stage"].unique().sort().to_list():
    print(f"\n### {st}: examples"); print(FP.filter(pl.col("stage") == st).sample(min(8, FP.filter(pl.col("stage") == st).height), seed=3).select(["pf"] + cols))
# for FP2 show who the true owner is
ex = FP.filter(pl.col("stage").str.starts_with("FP2")).sample(6, seed=5).join(
    s1.select(pl.col("entity_id").alias("true_owner"), owner_name="business_name", owner_addr="business_address"), on="true_owner")
print("\n### FP2 with the true owner"); print(ex.select("n1", "a1", "n2", "a2", "owner_name", "owner_addr"))
