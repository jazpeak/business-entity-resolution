"""Measure which existing lexical streams recover M011's dense-blocker misses."""
from pathlib import Path

import polars as pl

FN = pl.read_parquet("artifacts/fn_holdoutB_m011.parquet").filter(pl.col("stage") == "FN1 blocker miss")
B7 = Path("/path/to/Entity/experiments/b007_address/artifacts")
views = ["addr_abbr", "addr_numboost", "addr_abbr_numboost", "addr_numkey"]
rows = []
chosen_addr = None

for view in views:
    forward_all = []
    reverse_all = []
    for country in ["US", "India"]:
        forward_all.extend(pl.scan_parquet(B7 / f"fwd__{view}__{country}__{source}.parquet") for source in ["S2", "S3"])
        reverse_all.append(pl.scan_parquet(B7 / f"rev__{view}__{country}.parquet"))
    forward = pl.concat(forward_all).join(FN.lazy().select("s1", "a"), on=["s1", "a"], how="semi").collect()
    reverse = pl.concat(reverse_all).join(FN.lazy().select("s1", "a"), on=["s1", "a"], how="semi").collect()
    for kf, kr in [(1, 0), (3, 0), (5, 0), (10, 0), (3, 1), (5, 1), (10, 1), (10, 2)]:
        parts = []
        if kf:
            parts.append(forward.filter(pl.col("rank") <= kf).select("s1", "a"))
        if kr:
            parts.append(reverse.filter(pl.col("rank") <= kr).select("s1", "a"))
        recovered = pl.concat(parts).unique() if parts else pl.DataFrame(schema={"s1": pl.Utf8, "a": pl.Utf8})
        hit = FN.join(recovered, on=["s1", "a"], how="semi")
        if view == "addr_numboost" and (kf, kr) == (3, 1):
            chosen_addr = hit.select("s1", "a")
        rows.append(
            {
                "view": view,
                "forward_k": kf,
                "reverse_k": kr,
                "recovered": hit.height,
                "recovery_pct": 100 * hit.height / FN.height,
                "empty_recovered": hit.filter(pl.col("empty_addr")).height,
                "present_recovered": hit.filter(~pl.col("empty_addr")).height,
            }
        )

result = pl.DataFrame(rows).sort("recovered", descending=True)
result.write_csv("artifacts/blocker_miss_lexical_recovery.csv")
print(f"Dense blocker misses: {FN.height:,} ({FN.filter(pl.col('empty_addr')).height:,} empty address)")
print(result)

# Name-only reverse retrieval is the relevant safety net when the auxiliary
# address is empty; B003 already materialized top-3 over the full S1 index.
B3 = Path("/path/to/Entity/experiments/b003_reverse_all/artifacts")
name_rev = pl.concat(
    [pl.scan_parquet(B3 / f"rev__name_norm__{country}.parquet") for country in ["US", "India"]]
).join(FN.lazy().select("s1", "a"), on=["s1", "a"], how="semi").collect()
name_rows = []
for rank in [1, 2, 3]:
    recovered = name_rev.filter(pl.col("rank") <= rank).select("s1", "a").unique()
    hit = FN.join(recovered, on=["s1", "a"], how="semi")
    name_rows.append(
        {
            "reverse_k": rank,
            "recovered": hit.height,
            "recovery_pct": 100 * hit.height / FN.height,
            "empty_recovered": hit.filter(pl.col("empty_addr")).height,
            "present_recovered": hit.filter(~pl.col("empty_addr")).height,
        }
    )
name_result = pl.DataFrame(name_rows)
name_result.write_csv("artifacts/blocker_miss_name_recovery.csv")
print("\nNormalized-name reverse safety net")
print(name_result)

name_k3 = FN.join(name_rev.filter(pl.col("rank") <= 3).select("s1", "a").unique(), on=["s1", "a"], how="semi")
union = FN.join(pl.concat([chosen_addr, name_k3.select("s1", "a")]).unique(), on=["s1", "a"], how="semi")
union_summary = pl.DataFrame(
    {
        "safety_net": ["address numboost fwd3+rev1 UNION name-normalized rev3"],
        "recovered": [union.height],
        "recovery_pct": [100 * union.height / FN.height],
        "empty_recovered": [union.filter(pl.col("empty_addr")).height],
        "present_recovered": [union.filter(~pl.col("empty_addr")).height],
    }
)
union_summary.write_csv("artifacts/blocker_miss_combined_recovery.csv")
print("\nCombined low-budget safety net")
print(union_summary)
