"""Error decomposition for the saved M011 holdout-B scores.

The M011 candidate graph and decoder are the same as M010; M011 only adds the K7
cross-encoder features.  This makes the decomposition useful for locating the
remaining M010/M011 ceiling, while the M010-vs-M011 aggregate delta is reported
by ``results_m011.csv``.
"""
import hashlib
import sys

import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import COUNTRIES, load  # noqa: E402
from b001_lib import v_norm  # noqa: E402

M1 = "/path/to/Entity/experiments/m001_pipeline/artifacts"
M6 = "/path/to/Entity/experiments/m006_combined/artifacts"
OUT = "artifacts"
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_width_chars(240)


def is_holdout_b(entity_id: str) -> bool:
    return int(hashlib.sha1(entity_id.encode()).hexdigest()[8:16], 16) % 2 == 1


s1, aux, edges, split = load()
pop = (
    split.filter(pl.col("split") == "holdout")
    .select(pl.col("source1_entity_id").alias("s1"), "card", "country")
    .filter(pl.col("s1").map_elements(is_holdout_b, return_dtype=pl.Boolean))
)
scores = pl.read_parquet(f"{OUT}/holdoutB_scores_m011.parquet")
chosen = pl.read_csv(f"{OUT}/chosen_m011.csv").row(0, named=True)
tau, delta = chosen["tau"], chosen["delta"]

# One auxiliary record can have candidate owners from holdout-B and dev.  Rank
# globally first, then retain predictions owned by holdout-B S1 records.
ranked = scores.with_columns(rank=pl.col("pf").rank("ordinal", descending=True).over("a"))
winners = (
    ranked.filter(pl.col("rank") == 1)
    .join(ranked.filter(pl.col("rank") == 2).select("a", second_pf="pf"), on="a", how="left")
    .with_columns(pl.col("second_pf").fill_null(0.0))
)
accepted = winners.filter((pl.col("pf") >= tau) & (pl.col("pf") - pl.col("second_pf") >= delta)).select("s1", "a", "pf")
pred = accepted.join(pop.select("s1"), on="s1", how="semi")
truth = edges.join(pop.select("s1"), on="s1", how="semi")
tp = pred.join(truth, on=["s1", "a"], how="semi")

per_s1 = (
    pop.join(tp.group_by("s1").agg(tp=pl.len()), on="s1", how="left")
    .join(pred.group_by("s1").agg(pred=pl.len()), on="s1", how="left")
    .with_columns(pl.col("tp").fill_null(0), pl.col("pred").fill_null(0))
    .with_columns(
        f05=pl.when((pl.col("card") == 0) & (pl.col("pred") == 0))
        .then(1.0)
        .when(pl.col("tp") == 0)
        .then(0.0)
        .otherwise(
            1.25 * pl.col("tp")
            / (1.25 * pl.col("tp") + 0.25 * (pl.col("card") - pl.col("tp")) + (pl.col("pred") - pl.col("tp")))
        )
    )
)

aux_info = aux.select(
    pl.col("entity_id").alias("a"), "src", "native", "empty_addr", n2="business_name", a2="business_address"
)
s1_info = s1.select(pl.col("entity_id").alias("s1"), n1="business_name", a1="business_address")
winner_info = winners.select("a", "second_pf", winner_s1="s1", winner_pf="pf")
fn = (
    truth.join(pred, on=["s1", "a"], how="anti")
    .join(scores.select("s1", "a", "pf", "in_ce"), on=["s1", "a"], how="left")
    .join(winner_info, on="a", how="left")
    .with_columns(
        stage=pl.when(pl.col("pf").is_null())
        .then(pl.lit("FN1 blocker miss"))
        .when(~pl.col("in_ce"))
        .then(pl.lit("FN2 outside CE shortlist"))
        .when(pl.col("winner_s1") != pl.col("s1"))
        .then(pl.lit("FN5 wrong owner wins"))
        .when(pl.col("pf") < tau)
        .then(pl.lit("FN3 score below tau"))
        .otherwise(pl.lit("FN4 margin below delta"))
    )
    .join(pop.select("s1", "country", "card"), on="s1")
    .join(aux_info, on="a")
    .join(s1_info, on="s1")
)
fp = (
    pred.join(truth, on=["s1", "a"], how="anti")
    .join(edges.select("a", true_owner="s1"), on="a", how="left")
    .with_columns(
        stage=pl.when(pl.col("true_owner").is_null())
        .then(pl.lit("FP1 unmatched aux"))
        .otherwise(pl.lit("FP2 wrong owner"))
    )
    .join(pop.select("s1", "country", "card"), on="s1")
    .join(aux_info, on="a")
    .join(s1_info, on="s1")
)


def f05_of(df: pl.DataFrame) -> float:
    return df.with_columns(
        f=pl.when((pl.col("card") == 0) & (pl.col("pred") == 0))
        .then(1.0)
        .when(pl.col("tp") == 0)
        .then(0.0)
        .otherwise(
            1.25 * pl.col("tp")
            / (1.25 * pl.col("tp") + 0.25 * (pl.col("card") - pl.col("tp")) + (pl.col("pred") - pl.col("tp")))
        )
    )["f"].mean()


baseline = per_s1["f05"].mean()


def fn_gain(stage: str | None = None) -> float:
    chosen_fn = fn if stage is None else fn.filter(pl.col("stage") == stage)
    delta_by_s1 = chosen_fn.group_by("s1").agg(d=pl.len())
    x = per_s1.join(delta_by_s1, on="s1", how="left").with_columns(pl.col("d").fill_null(0))
    return f05_of(x.with_columns(tp=pl.col("tp") + pl.col("d"), pred=pl.col("pred") + pl.col("d"))) - baseline


def fp_gain(stage: str | None = None) -> float:
    chosen_fp = fp if stage is None else fp.filter(pl.col("stage") == stage)
    delta_by_s1 = chosen_fp.group_by("s1").agg(d=pl.len())
    x = per_s1.join(delta_by_s1, on="s1", how="left").with_columns(pl.col("d").fill_null(0))
    return f05_of(x.with_columns(pred=pl.col("pred") - pl.col("d"))) - baseline


stage_rows = []
for stage in sorted(fn["stage"].unique().to_list()):
    n = fn.filter(pl.col("stage") == stage).height
    stage_rows.append({"kind": "FN", "stage": stage, "n": n, "pct": 100 * n / fn.height, "oracle_gain": fn_gain(stage)})
for stage in sorted(fp["stage"].unique().to_list()):
    n = fp.filter(pl.col("stage") == stage).height
    stage_rows.append({"kind": "FP", "stage": stage, "n": n, "pct": 100 * n / fp.height, "oracle_gain": fp_gain(stage)})
stages = pl.DataFrame(stage_rows)

# Slice true edges and report recovery, including exact-normalized-name ambiguity.
pair_features = pl.concat(
    [
        pl.read_parquet(f"{M1}/pairs__{country}.parquet", columns=["s1", "a", "part", "tr_tset", "ad_tset", "num_state"])
        .filter(pl.col("part") == "holdoutB")
        .drop("part")
        for country in COUNTRIES
    ]
)
s1_norm = s1.select(pl.col("entity_id").alias("s1"), "country", "business_name").with_columns(
    norm_name=pl.col("business_name").map_elements(v_norm, return_dtype=pl.Utf8)
)
name_fanout = s1_norm.group_by("country", "norm_name").agg(name_fanout=pl.len())
true_slices = (
    truth.join(pop.select("s1", "country", "card"), on="s1")
    .join(aux_info, on="a")
    .join(pair_features, on=["s1", "a"], how="left")
    .join(s1_norm.join(name_fanout, on=["country", "norm_name"]).select("s1", "name_fanout"), on="s1")
    .join(fn.select("s1", "a", missed=pl.lit(True)), on=["s1", "a"], how="left")
    .with_columns(
        pl.col("missed").fill_null(False),
        address=pl.when(pl.col("empty_addr")).then(pl.lit("empty")).otherwise(pl.lit("present")),
        name_ambiguity=pl.when(pl.col("name_fanout") == 1)
        .then(pl.lit("unique"))
        .when(pl.col("name_fanout") <= 3)
        .then(pl.lit("2-3 owners"))
        .otherwise(pl.lit("4+ owners")),
        name_similarity=pl.when(pl.col("tr_tset").is_null())
        .then(pl.lit("no candidate"))
        .when(pl.col("tr_tset") >= 90)
        .then(pl.lit("90+"))
        .when(pl.col("tr_tset") >= 70)
        .then(pl.lit("70-90"))
        .when(pl.col("tr_tset") >= 50)
        .then(pl.lit("50-70"))
        .otherwise(pl.lit("<50")),
        card_bin=pl.col("card").clip(1, 6).cast(pl.Utf8),
    )
)


def slice_table(column: str, data: pl.DataFrame = true_slices) -> pl.DataFrame:
    return (
        data.group_by(column)
        .agg(true_edges=pl.len(), missed=pl.col("missed").sum())
        .with_columns(found_pct=100 * (1 - pl.col("missed") / pl.col("true_edges")), share_of_all_fn=100 * pl.col("missed") / fn.height)
        .with_columns(slice=pl.lit(column), value=pl.col(column).cast(pl.Utf8))
        .select("slice", "value", "true_edges", "missed", "found_pct", "share_of_all_fn")
    )


slices = pl.concat([slice_table(c) for c in ["country", "src", "native", "address", "name_ambiguity", "name_similarity", "card_bin"]])
empty_name = slice_table("name_ambiguity", true_slices.filter(pl.col("empty_addr"))).with_columns(slice=pl.lit("empty/name_ambiguity"))
slices = pl.concat([slices, empty_name])

# Compare against M006's persisted errors to quantify what the wider shortlist,
# name-only model, HN-v2, and K7 ensemble collectively changed.
fn6 = pl.read_parquet(f"{M6}/fn_holdoutB_m006.parquet", columns=["s1", "a"])
fp6 = pl.read_parquet(f"{M6}/fp_holdoutB_m006.parquet", columns=["s1", "a"])
transition = pl.DataFrame(
    {
        "metric": ["FN", "FP"],
        "m006": [fn6.height, fp6.height],
        "m011": [fn.height, fp.height],
        "fixed_from_m006": [fn6.join(fn, on=["s1", "a"], how="anti").height, fp6.join(fp, on=["s1", "a"], how="anti").height],
        "new_in_m011": [fn.join(fn6, on=["s1", "a"], how="anti").height, fp.join(fp6, on=["s1", "a"], how="anti").height],
    }
)

summary = pl.DataFrame(
    {
        "metric": ["macro_f05", "precision", "recall", "true_edges", "predicted", "tp", "fn", "fp", "all_fn_oracle_gain", "all_fp_oracle_gain"],
        "value": [
            baseline,
            tp.height / pred.height,
            tp.height / truth.height,
            truth.height,
            pred.height,
            tp.height,
            fn.height,
            fp.height,
            fn_gain(),
            fp_gain(),
        ],
    }
)

summary.write_csv(f"{OUT}/error_summary_m011.csv")
stages.write_csv(f"{OUT}/error_stages_m011.csv")
slices.write_csv(f"{OUT}/error_slices_m011.csv")
transition.write_csv(f"{OUT}/error_transition_m006_m011.csv")
fn.write_parquet(f"{OUT}/fn_holdoutB_m011.parquet")
fp.write_parquet(f"{OUT}/fp_holdoutB_m011.parquet")
per_s1.write_parquet(f"{OUT}/per_s1_holdoutB_m011.parquet")

print(f"M011 holdoutB macro F0.5 {baseline:.6f} (tau={tau}, delta={delta})")
print(summary)
print("\nError stages and oracle headroom")
print(stages.sort("kind", "n", descending=[False, True]))
print("\nSlices")
print(slices.sort("slice", "value"))
print("\nM006 -> M011 transitions")
print(transition)
