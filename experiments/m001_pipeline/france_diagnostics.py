"""Label-free M001 test diagnostics, with France compared to US and India."""
import os
import numpy as np
import polars as pl
import lightgbm as lgb

ART = "artifacts_test"
OUT = "artifacts/france_diagnostics"
TAU, DELTA = 0.6, 0.3
os.makedirs(OUT, exist_ok=True)
model = lgb.Booster(model_file="artifacts/lgbm_m001.txt")
features = model.feature_name()
quantiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def qrows(country, level, frame, columns):
    rows = []
    for col in columns:
        vals = frame[col].drop_nulls()
        for q in quantiles:
            rows.append({"country": country, "level": level, "metric": col,
                         "quantile": q, "value": vals.quantile(q)})
    return rows


summary, distributions = [], []
for country in ["France", "India", "US"]:
    path = f"{ART}/pairs__{country}.parquet"
    cols = ["s1", "a", "score", "gap_aux", "aux_margin", "is_aux_top1",
            "nm_tsort", "ad_tset", "num_state", "num_jaccard", "is_s3"]
    P = pl.read_parquet(path, columns=list(dict.fromkeys(cols + features)))
    S = P.select(cols).with_columns(
        p=pl.Series(model.predict(P.select(features).to_numpy().astype(np.float32)).astype(np.float32))
    )
    X = S.with_columns(owner_rank=pl.col("p").rank("ordinal", descending=True).over("a"))
    second = X.filter(pl.col("owner_rank") == 2).select("a", owner_p2="p")
    best = (X.filter(pl.col("owner_rank") == 1).join(second, on="a", how="left")
            .with_columns(pl.col("owner_p2").fill_null(0.0))
            .with_columns(owner_margin=pl.col("p") - pl.col("owner_p2")))
    best = best.with_columns(
        accepted=(pl.col("p") >= TAU) & (pl.col("owner_margin") >= DELTA),
        reject_low_p=pl.col("p") < TAU,
        reject_margin=(pl.col("p") >= TAU) & (pl.col("owner_margin") < DELTA),
    )
    s1 = S.group_by("s1").agg(candidates=pl.len(), candidate_p_max=pl.col("p").max())
    acc = best.filter(pl.col("accepted")).group_by("s1").agg(
        predicted=pl.len(), accepted_p_mean=pl.col("p").mean(),
        accepted_margin_mean=pl.col("owner_margin").mean())
    s1 = s1.join(acc, on="s1", how="left").with_columns(
        pl.col("predicted").fill_null(0), pl.col("accepted_p_mean").fill_null(-1),
        pl.col("accepted_margin_mean").fill_null(-1))

    summary.append({
        "country": country, "s1": s1.height, "pairs": S.height, "aux": best.height,
        "candidates_per_s1": S.height / s1.height,
        "pair_p_mean": S["p"].mean(), "owner_p_mean": best["p"].mean(),
        "owner_margin_mean": best["owner_margin"].mean(),
        "aux_accepted_pct": best["accepted"].mean() * 100,
        "aux_reject_low_p_pct": best["reject_low_p"].mean() * 100,
        "aux_reject_margin_pct": best["reject_margin"].mean() * 100,
        "predictions_per_s1": s1["predicted"].mean(),
        "pred_empty_pct": (s1["predicted"] == 0).mean() * 100,
        "owner_num_equal_pct": (best["num_state"] == 1).mean() * 100,
        "owner_num_conflict_pct": (best["num_state"] == 0).mean() * 100,
        "owner_num_missing_pct": (best["num_state"] == 2).mean() * 100,
        "owner_is_dense_top1_pct": best["is_aux_top1"].mean() * 100,
    })
    distributions += qrows(country, "pair", S, ["p", "score", "gap_aux", "nm_tsort", "ad_tset", "num_jaccard"])
    distributions += qrows(country, "owner", best, ["p", "owner_margin", "score", "gap_aux", "nm_tsort", "ad_tset", "num_jaccard"])
    distributions += qrows(country, "s1", s1, ["predicted", "candidate_p_max"])
    print(country, summary[-1], flush=True)

pl.DataFrame(summary).write_csv(f"{OUT}/country_summary.csv")
pl.DataFrame(distributions).write_csv(f"{OUT}/quantiles.csv")
