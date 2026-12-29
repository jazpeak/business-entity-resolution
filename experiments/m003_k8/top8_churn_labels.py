"""Measure labels of OOF3-vs-OOF2 top-8 boundary swaps; no model fitting."""
import polars as pl


ARTIFACTS = "/path/to/Entity/experiments/m003_k8/artifacts"
pairs = pl.read_parquet(f"{ARTIFACTS}/oof3_probabilities.parquet")

ranks = pairs.with_columns(
    pl.col("p_new_oof3").rank("ordinal", descending=True).over("s1").alias("rank_new"),
    pl.col("p_old_oof2").rank("ordinal", descending=True).over("s1").alias("rank_old"),
)

rows = []
for fold in ("A0", "A1a", "A1b"):
    for country in ("US", "India"):
        group = ranks.filter(
            (pl.col("fold") == fold) & (pl.col("country") == country)
        )
        churned_in = group.filter(
            (pl.col("rank_new") <= 8) & (pl.col("rank_old") > 8)
        )
        churned_out = group.filter(
            (pl.col("rank_old") <= 8) & (pl.col("rank_new") > 8)
        )
        in_rate = churned_in["label"].mean()
        out_rate = churned_out["label"].mean()
        rows.append(
            {
                "fold": fold,
                "country": country,
                "churned_in_count": churned_in.height,
                "churned_in_positive_rate": in_rate,
                "churned_out_count": churned_out.height,
                "churned_out_positive_rate": out_rate,
                "positive_rate_delta_in_minus_out": in_rate - out_rate,
            }
        )

result = pl.DataFrame(rows)
result.write_csv(f"{ARTIFACTS}/selfcheck_top8_churn_labels.csv")
print(result)
