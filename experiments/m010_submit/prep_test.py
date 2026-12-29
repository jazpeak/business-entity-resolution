"""M010 test inputs for the M009 '1+2 + HN v2' system.

Shortlist per test S1 (same rule as M008): M001 top-5 + ranks 6-10 with M001 p >= 0.01 (M001 p = m002_mdeberta/artifacts_test/base__*.parquet).
  artifacts/test_meta.parquet   s1, a, ce_rank, country            (every shortlist pair)
  artifacts/ce_test_{0,1}.parquet   M004 [MISSING]-tag text, 2 shards for parallel scoring
  artifacts/nce_test.parquet    empty-address shortlist pairs for the name-only cross-encoder
"""
import os, sys
import polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import rd  # noqa: E402

T = "/path/to/Entity/student_resource/dataset/test"
B = "/path/to/Entity/experiments/m002_mdeberta/artifacts_test"
TAG = "[MISSING]"
os.makedirs("artifacts", exist_ok=True)
s1 = rd(f"{T}/test_source1.tsv")
aux = pl.concat([rd(f"{T}/test_source2.tsv"), rd(f"{T}/test_source3.tsv")])
V1 = s1.select(s1="entity_id", name1="business_name", addr1="business_address")
V2 = aux.select(a="entity_id", name2="business_name", addr2="business_address")
parts = []
for c in ["France", "India", "US"]:
    b = pl.read_parquet(f"{B}/base__{c}.parquet").with_columns(ce_rank=pl.col("p").rank("ordinal", descending=True).over("s1"))
    parts.append(b.filter((pl.col("ce_rank") <= 5) | ((pl.col("ce_rank") <= 10) & (pl.col("p") >= 0.01))).with_columns(country=pl.lit(c)))
M = pl.concat(parts)
M.select("s1", "a", "ce_rank", "country").write_parquet("artifacts/test_meta.parquet")
X = M.join(V1, on="s1").join(V2, on="a")
e = pl.col("addr2") == ""
X = X.with_columns(addr1=pl.when(e).then(pl.lit(TAG)).otherwise(pl.col("addr1")), addr2=pl.when(e).then(pl.lit(TAG)).otherwise(pl.col("addr2")),
                   label=pl.lit(0, pl.Int8), ce_part=pl.lit("test"))
assert X.height == M.height, "text join lost pairs"
X = X.with_row_index("i")
for k in range(2):
    X.filter(pl.col("i") % 2 == k).drop("i").write_parquet(f"artifacts/ce_test_{k}.parquet")
X.filter(pl.col("addr2") == TAG).drop("i").write_parquet("artifacts/nce_test.parquet")
print(M.group_by("country").agg(pairs=pl.len(), s1=pl.col("s1").n_unique(), per_s1=pl.len() / pl.col("s1").n_unique()).sort("country"))
print(f"shortlist {M.height:,} pairs | empty-address (name-only) {X.filter(pl.col('addr2') == TAG).height:,} | test S1 {s1.height:,}, with shortlist {M['s1'].n_unique():,}")
