"""Small cross-tabs over persisted M011 errors (no score-table reload)."""
import sys

import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
from b001_lib import v_norm  # noqa: E402

OUT = "artifacts"
s1, _, _, _ = load()
fn = pl.read_parquet(f"{OUT}/fn_holdoutB_m011.parquet")

s1_norm = s1.select(pl.col("entity_id").alias("s1"), "country", "business_name").with_columns(
    norm_name=pl.col("business_name").map_elements(v_norm, return_dtype=pl.Utf8)
)
fanout = s1_norm.group_by("country", "norm_name").agg(name_fanout=pl.len())
fn = (
    fn.join(s1_norm.join(fanout, on=["country", "norm_name"]).select("s1", "name_fanout"), on="s1")
    .with_columns(
        address=pl.when(pl.col("empty_addr")).then(pl.lit("empty")).otherwise(pl.lit("present")),
        ambiguity=pl.when(pl.col("name_fanout") == 1)
        .then(pl.lit("unique"))
        .when(pl.col("name_fanout") <= 3)
        .then(pl.lit("2-3 owners"))
        .otherwise(pl.lit("4+ owners")),
    )
)

stage_address = (
    fn.group_by("stage", "address")
    .agg(n=pl.len())
    .with_columns(pct_of_all_fn=100 * pl.col("n") / fn.height)
    .sort("stage", "address")
)
stage_ambiguity = (
    fn.filter(pl.col("empty_addr"))
    .group_by("stage", "ambiguity")
    .agg(n=pl.len())
    .with_columns(pct_of_empty_fn=100 * pl.col("n") / pl.col("n").sum())
    .sort("stage", "ambiguity")
)
country_address = (
    fn.group_by("country", "address")
    .agg(n=pl.len())
    .with_columns(pct_of_all_fn=100 * pl.col("n") / fn.height)
    .sort("country", "address")
)

stage_address.write_csv(f"{OUT}/fn_stage_by_address_m011.csv")
stage_ambiguity.write_csv(f"{OUT}/fn_empty_stage_by_ambiguity_m011.csv")
country_address.write_csv(f"{OUT}/fn_country_by_address_m011.csv")
print("Stage x address")
print(stage_address)
print("\nEmpty-address stage x name ambiguity")
print(stage_ambiguity)
print("\nCountry x address")
print(country_address)
