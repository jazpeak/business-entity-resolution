"""Test shortlist (m010_submit/artifacts/test_meta.parquet) in the K7 input format (raw addresses, no [MISSING] tag), 2 shards."""
import sys
import polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import rd  # noqa: E402
T = "/path/to/Entity/student_resource/dataset/test"
s1 = rd(f"{T}/test_source1.tsv").select(s1="entity_id", name1="business_name", addr1="business_address")
aux = pl.concat([rd(f"{T}/test_source2.tsv"), rd(f"{T}/test_source3.tsv")]).select(a="entity_id", name2="business_name", addr2="business_address")
m = pl.read_parquet("/path/to/Entity/experiments/m010_submit/artifacts/test_meta.parquet").select("s1", "a")
x = m.join(s1, on="s1").join(aux, on="a").with_columns(label=pl.lit(0, pl.Int8), ce_part=pl.lit("test")).with_row_index("i")
assert x.height == m.height
for k in range(2): x.filter(pl.col("i") % 2 == k).drop("i").write_parquet(f"test/k7_in_{k}.parquet")
print("test pairs", x.height)
