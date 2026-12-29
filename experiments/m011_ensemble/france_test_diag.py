"""Label-free test diagnostics by country (M010 submission): is France under-predicting?
Per aux record: assigned or not (M010), best M004 CE probability over its shortlist pairs, best M001 p; by source and empty address."""
import sys
import polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import rd  # noqa: E402
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220)
T = "/path/to/Entity/student_resource/dataset/test"; A = "/path/to/Entity/experiments/m010_submit/artifacts"
aux = pl.concat([rd(f"{T}/test_source2.tsv").with_columns(src=pl.lit("S2")), rd(f"{T}/test_source3.tsv").with_columns(src=pl.lit("S3"))]).select(
    a="entity_id", country="country", src="src", empty=pl.col("business_address") == "")
meta = pl.read_parquet(f"{A}/test_meta.parquet")
ce = pl.concat([pl.read_parquet(f"{A}/ce_test_scores_{k}.parquet") for k in range(2)]).with_columns(q=1 / (1 + (-pl.col("ce_logit")).exp()))
best_ce = ce.group_by("a").agg(ce_best=pl.col("q").max(), ce_second=pl.col("q").sort(descending=True).get(1, null_on_oob=True))
base = pl.concat([pl.read_parquet(f"/path/to/Entity/experiments/m002_mdeberta/artifacts_test/base__{c}.parquet") for c in ["France", "India", "US"]])
best_p = base.group_by("a").agg(p_best=pl.col("p").max())
assigned = pl.read_parquet(f"{A}/test_predictions.parquet").select("a", "pf").with_columns(assigned=pl.lit(True))
X = (aux.join(best_p, on="a", how="left").join(best_ce, on="a", how="left").join(assigned, on="a", how="left")
        .with_columns(pl.col("assigned").fill_null(False), in_blocker=pl.col("p_best").is_not_null(), in_shortlist=pl.col("ce_best").is_not_null()))
agg = lambda g: X.group_by(g).agg(aux=pl.len(), assigned_pct=pl.col("assigned").mean() * 100, in_shortlist_pct=pl.col("in_shortlist").mean() * 100,
    ce_best_ge_0_9=(pl.col("ce_best") >= 0.9).mean() * 100, ce_uncertain_0_3_0_9=((pl.col("ce_best") >= 0.3) & (pl.col("ce_best") < 0.9)).mean() * 100,
    ce_best_lt_0_3=(pl.col("ce_best") < 0.3).mean() * 100, twin_close=((pl.col("ce_best") >= 0.5) & (pl.col("ce_second") >= pl.col("ce_best") - 0.1)).mean() * 100).sort(g)
print("=== per country (train reference: 74% of aux records belong to some S1) ==="); print(agg(["country"]))
print("\n=== per country x source ==="); print(agg(["country", "src"]))
print("\n=== per country x empty address ==="); print(agg(["country", "empty"]))
X.write_parquet("artifacts/test_aux_diag.parquet")
