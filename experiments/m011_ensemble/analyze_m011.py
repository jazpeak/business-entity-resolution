"""M011 (M009 + K7 cross-encoder ensemble) holdoutB error analysis: composition of misses / false matches, under-prediction,
near-threshold mass, and change vs M006. Categories as in reports/build_error_composition_pdf.py, house numbers via common/hn2.py."""
import hashlib, sys
import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
from b001_lib import v_norm, v_translit  # noqa: E402
from hn2 import compare  # noqa: E402
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(230); pl.Config.set_fmt_str_lengths(60)
M6 = "/path/to/Entity/experiments/m006_combined/artifacts"

s1, aux, edges, split = load()
pop = (split.filter(pl.col("split") == "holdout").select(pl.col("source1_entity_id").alias("s1"), "card", "country")
            .filter(pl.col("s1").map_elements(lambda x: int(hashlib.sha1(x.encode()).hexdigest()[8:16], 16) % 2 == 1, return_dtype=pl.Boolean)))
S = pl.read_parquet("artifacts/holdoutB_scores_m011.parquet")
ch = pl.read_csv("artifacts/chosen_m011.csv").row(0, named=True); TAU, DELTA = ch["tau"], ch["delta"]
X = S.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
W = X.filter(pl.col("r") == 1).join(X.filter(pl.col("r") == 2).select("a", p2="pf"), on="a", how="left").with_columns(pl.col("p2").fill_null(0.0))
acc = W.filter((pl.col("pf") >= TAU) & (pl.col("pf") - pl.col("p2") >= DELTA)).select("s1", "a")
Pb = acc.join(pop.select("s1"), on="s1", how="semi")
true_e = edges.join(pop.select("s1"), on="s1", how="semi")
per = (pop.join(Pb.join(edges, on=["s1", "a"], how="semi").group_by("s1").agg(t=pl.len()), on="s1", how="left")
          .join(Pb.group_by("s1").agg(k=pl.len()), on="s1", how="left").with_columns(pl.col("t").fill_null(0), pl.col("k").fill_null(0)))
def f05_of(df):
    return df.with_columns(f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.0).when(pl.col("t") == 0).then(0.0)
        .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t")) + (pl.col("k") - pl.col("t")))))
per = f05_of(per); BASE = per["f"].mean()
print(f"M011 holdoutB macro F0.5 = {BASE:.5f} (tau {TAU}, delta {DELTA}) | M009 0.98925 | M006 0.98761")

A = aux.select(pl.col("entity_id").alias("a"), "src", "native", "empty_addr", n2="business_name", a2="business_address")
T1 = s1.select(pl.col("entity_id").alias("s1"), n1="business_name", a1="business_address")
FN = (true_e.join(Pb, on=["s1", "a"], how="anti").join(S.select("s1", "a", "pf", "in_ce"), on=["s1", "a"], how="left")
            .join(W.select("a", best_s1="s1", best_pf="pf", p2="p2"), on="a", how="left")
            .with_columns(stage=pl.when(pl.col("pf").is_null()).then(pl.lit("FN1 blocker miss"))
                               .when(~pl.col("in_ce")).then(pl.lit("FN2 outside CE shortlist"))
                               .when(pl.col("best_s1") != pl.col("s1")).then(pl.lit("FN5 another S1 scored higher"))
                               .when(pl.col("pf") < TAU).then(pl.lit("FN3 score below tau"))
                               .otherwise(pl.lit("FN4 margin to 2nd S1 < delta")))
            .join(pop.select("s1", "country", "card"), on="s1").join(A, on="a").join(T1, on="s1"))
FP = (Pb.join(edges, on=["s1", "a"], how="anti").join(edges.select("a", true_owner="s1"), on="a", how="left")
        .join(S.select("s1", "a", "pf"), on=["s1", "a"], how="left").join(W.select("a", p2="p2"), on="a", how="left")
        .with_columns(stage=pl.when(pl.col("true_owner").is_null()).then(pl.lit("FP1 aux belongs to no S1")).otherwise(pl.lit("FP2 aux belongs to another S1")))
        .join(pop.select("s1", "country", "card"), on="s1").join(A, on="a").join(T1, on="s1"))

def conditions(df):
    ns = cpdist([v_translit(x) for x in df["n1"].to_list()], [v_translit(x) for x in df["n2"].to_list()], scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
    ad = cpdist([x.lower() for x in df["a1"].to_list()], [x.lower() for x in df["a2"].to_list()], scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
    h = [compare(x, y) for x, y in zip(df["a1"].to_list(), df["a2"].to_list())]
    hn = ["missing" if d["hn2_state"] > 0 else "equal" if d["hn2_eq"] == 1 else "same number elsewhere" if d["hn2_in_other"] == 1
          else "truncated" if d["hn2_trunc"] == 1 else "off by <=10" if d["hn2_mindiff"] <= 10 else "different" for d in h]
    return df.with_columns(name_sim=pl.Series(ns), addr_sim=pl.Series(ad), hn=pl.Series(hn))
FN, FP = conditions(FN), conditions(FP)
S1n = s1.select(pl.col("entity_id").alias("s1"), "country", "business_name").with_columns(nn=pl.col("business_name").map_elements(v_norm, return_dtype=pl.Utf8))
fan = S1n.group_by("country", "nn").agg(same=pl.len())
FN = FN.join(S1n.join(fan, on=["country", "nn"]).select("s1", "same"), on="s1", how="left")
FN = FN.with_columns(cat=pl.when(pl.col("empty_addr") & (pl.col("same") > 1)).then(pl.lit("E1 empty addr, shared name (unresolvable)"))
    .when(pl.col("empty_addr")).then(pl.lit("E2 empty addr, unique name")).when(pl.col("name_sim") < 50).then(pl.lit("A1 alias name"))
    .when(pl.col("hn").is_in(["different", "off by <=10", "truncated"])).then(pl.lit("A2 house number differs"))
    .when(pl.col("hn") == "missing").then(pl.lit("A3 house number missing a side"))
    .when((pl.col("name_sim") < 80) | (pl.col("addr_sim") < 60)).then(pl.lit("A4 name/address heavily changed"))
    .otherwise(pl.lit("A5 near-identical (model error)")))
FP = FP.with_columns(cat=pl.when(pl.col("empty_addr")).then(pl.lit("P1 empty-address record"))
    .when((pl.col("name_sim") >= 85) & pl.col("hn").is_in(["different", "off by <=10", "truncated"])).then(pl.lit("P3 same name, different house number"))
    .when((pl.col("name_sim") >= 85) & (pl.col("addr_sim") < 60)).then(pl.lit("P4 same name, different address"))
    .when(pl.col("name_sim") >= 85).then(pl.lit("P5 same name, similar address (twin)"))
    .when(pl.col("addr_sim") >= 80).then(pl.lit("P6 same address, different name")).otherwise(pl.lit("P7 other")))

def gain_fn(sub):
    d = sub.group_by("s1").agg(d=pl.len())
    return f05_of(per.drop("f").join(d, on="s1", how="left").with_columns(pl.col("d").fill_null(0)).with_columns(t=pl.col("t") + pl.col("d"), k=pl.col("k") + pl.col("d")))["f"].mean() - BASE
def gain_fp(sub):
    d = sub.group_by("s1").agg(d=pl.len())
    return f05_of(per.drop("f").join(d, on="s1", how="left").with_columns(pl.col("d").fill_null(0)).with_columns(k=pl.col("k") - pl.col("d")))["f"].mean() - BASE
def comp(df, col, g):
    return pl.DataFrame([{col: v, "n": (sub := df.filter(pl.col(col) == v)).height, "share_pct": round(sub.height / df.height * 100, 1), "gain_if_fixed": round(g(sub), 5)}
                         for v in sorted(df[col].unique().to_list())])
print(f"\ntrue edges {true_e.height:,} | predicted {Pb.height:,} | FN {FN.height:,} ({FN.height/true_e.height:.2%}) | FP {FP.height:,} ({FP.height/Pb.height:.2%})"
      f" | all FN fixed +{gain_fn(FN):.4f} | all FP fixed +{gain_fp(FP):.4f}")
print("\n=== missed matches by cause ==="); print(comp(FN, "cat", gain_fn))
print("\n=== missed matches by stage ==="); print(comp(FN, "stage", gain_fn))
print("\n=== stage x cause ==="); print(FN.group_by("stage", "cat").len().sort("stage", "len", descending=[False, True]))
print("\n=== false matches by type ==="); print(comp(FP, "cat", gain_fp)); print(comp(FP, "stage", gain_fp))
print("\n=== house-number state (records with address): misses vs false matches ===")
print(comp(FN.filter(~pl.col("empty_addr")), "hn", gain_fn)); print(comp(FP.filter(~pl.col("empty_addr")), "hn", gain_fp))

print("\n=== UNDER-PREDICTION: predicted vs true matches per S1 ===")
up = per.with_columns(cb=pl.col("card").clip(0, 6)).group_by("country", "cb").agg(s1=pl.len(), true_per_s1=pl.col("card").mean(), pred_per_s1=pl.col("k").mean(),
        tp_per_s1=pl.col("t").mean(), f05=pl.col("f").mean(), s1_with_miss_pct=(pl.col("t") < pl.col("card")).mean() * 100).sort("country", "cb")
print(up)
print("\n=== near-threshold mass: missed true matches that were the aux's best S1, by fused score ===")
nb = FN.filter(pl.col("stage").is_in(["FN3 score below tau", "FN4 margin to 2nd S1 < delta"])).with_columns(
    band=pl.col("pf").cut([0.3, 0.5, 0.6, 0.65, TAU], labels=["<0.3", "0.3-0.5", "0.5-0.6", "0.6-0.65", f"0.65-{TAU}", f">={TAU} (margin)"]))
print(nb.group_by("band").agg(n=pl.len(), empty_addr=pl.col("empty_addr").sum()).sort("band"))
fpb = FP.with_columns(band=pl.col("pf").cut([0.8, 0.9, 0.95, 0.99], labels=[f"{TAU}-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.99", ">=0.99"]))
print("false matches by fused score:"); print(fpb.group_by("band").len().sort("band"))

print("\n=== change vs M006 ===")
fn6 = pl.read_parquet(f"{M6}/fn_holdoutB_m006.parquet").select("s1", "a"); fp6 = pl.read_parquet(f"{M6}/fp_holdoutB_m006.parquet").select("s1", "a")
print(f"missed: M006 {fn6.height:,} -> M011 {FN.height:,} | fixed {fn6.join(FN, on=['s1','a'], how='anti').height:,} | newly missed {FN.join(fn6, on=['s1','a'], how='anti').height:,}")
print(f"false:  M006 {fp6.height:,} -> M011 {FP.height:,} | removed {fp6.join(FP, on=['s1','a'], how='anti').height:,} | new {FP.join(fp6, on=['s1','a'], how='anti').height:,}")
cols = ["pf", "country", "n1", "a1", "n2", "a2"]
for c in ["A2 house number differs", "A5 near-identical (model error)", "E2 empty addr, unique name"]:
    d = FN.filter(pl.col("cat") == c); print(f"\n### missed: {c}"); print(d.sample(min(6, d.height), seed=7).select(cols))
for c in ["P3 same name, different house number", "P5 same name, similar address (twin)"]:
    d = FP.filter(pl.col("cat") == c); print(f"\n### false: {c}"); print(d.sample(min(5, d.height), seed=7).select(cols))
FN.write_parquet("artifacts/fn_holdoutB_m011.parquet"); FP.write_parquet("artifacts/fp_holdoutB_m011.parquet"); per.write_parquet("artifacts/per_s1_holdoutB_m011.parquet")
