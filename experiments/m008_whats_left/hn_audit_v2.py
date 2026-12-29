"""Re-audit with parser v2 on the same pairs as hn_audit.py (artifacts/hn_audit.parquet)."""
import sys
import polars as pl
from anyascii import anyascii
sys.path.insert(0, "/path/to/Entity/experiments/common")
from hn2 import compare, parse_hn  # noqa: E402
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(200)
R = pl.read_parquet("artifacts/hn_audit.parquet")
F = pl.DataFrame([compare(a, b) for a, b in zip(R["a1"].to_list(), R["a2"].to_list())])
R = pl.concat([R, F], how="horizontal").with_columns(
    v2=pl.when(pl.col("hn2_state") > 0).then(pl.lit("missing on a side")).when(pl.col("hn2_eq") == 1).then(pl.lit("equal"))
         .when(pl.col("hn2_in_other") == 1).then(pl.lit("same number present (order differs)"))
         .when(pl.col("hn2_trunc") == 1).then(pl.lit("truncated")).when(pl.col("hn2_mindiff") <= 10).then(pl.lit("off by <=10"))
         .otherwise(pl.lit("different")),
    v1_agree=pl.col("cause") == "equal")
agree = lambda c: (pl.col(c)).mean() * 100
print("=== share of pairs where the house number AGREES  (v1 = old parser exact; v2 = equal or same number present)")
print(R.group_by("country", "label").agg(v1_agree=agree("v1_agree"), v2_equal=(pl.col("v2") == "equal").mean() * 100,
      v2_agree=pl.col("v2").is_in(["equal", "same number present (order differs)"]).mean() * 100).sort("country", "label"))
print("\n=== v2 outcome, TRUE pairs vs hard non-matches")
print(R.group_by("country", "label", "v2").len().with_columns(pct=(pl.col("len") / pl.col("len").sum().over("country", "label") * 100).round(2))
       .sort("country", "label", "len", descending=[False, True, True]))
for ctry in ["US", "India"]:
    ex = R.filter((pl.col("label") == 1) & (pl.col("country") == ctry) & (pl.col("v2") == "different"))
    print(f"\n--- remaining TRUE-pair 'different' under v2, {ctry} ({ex.height:,}):")
    for r in ex.sample(min(8, ex.height), seed=4).iter_rows(named=True):
        print(f"   {parse_hn(r['a1'])[0]!r:8} vs {parse_hn(r['a2'])[0]!r:8} | {anyascii(r['a1'])[:65]} || {anyascii(r['a2'])[:65]}")
