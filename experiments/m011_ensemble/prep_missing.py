"""M011: score the pairs of our M008 shortlist that the teammate's K7 cross-encoder did not score, with their K7 model
(their input format = raw addresses, no [MISSING] tag), so every shortlist pair has a K7 score."""
import sys
import polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
K = "/path/to/Entity/experiments/m003_k8/artifacts/k7_oof3"
s1, aux, _, _ = load()
k7 = pl.concat([pl.read_parquet(f"{K}/{f}.parquet").select("s1", "a") for f in ["ce_A1", "ce_holdoutB", "dev_competitors_B_scores"]]).unique()
m = pl.read_parquet("/path/to/Entity/experiments/m008_whats_left/artifacts/top10_meta.parquet")
miss = (m.join(k7, on=["s1", "a"], how="anti")
         .join(s1.select(s1="entity_id", name1="business_name", addr1="business_address"), on="s1")
         .join(aux.select(a="entity_id", name2="business_name", addr2="business_address"), on="a")
         .with_columns(label=pl.lit(0, pl.Int8)))
miss.write_parquet("artifacts/k7_missing.parquet")
print(miss.group_by("ce_part").len().sort("ce_part"))
