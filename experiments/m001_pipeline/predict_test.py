"""M001 on TEST: score every candidate pair with the frozen LightGBM, decode with the frozen one-owner + margin rule
(tau 0.6, delta 0.3, chosen on holdoutA), write output/matching_results.tsv and output/candidate_pairs.tsv, then validate.

candidate_pairs.tsv = exactly the pairs the model scores (every pair in artifacts_test/pairs__*.parquet).
"""
import os, subprocess, sys, time
import numpy as np
import polars as pl
import lightgbm as lgb

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import rd  # noqa: E402

TAU, DELTA = 0.6, 0.3
T = "/path/to/Entity/student_resource/dataset/test"
SUB = "/path/to/Entity/submissions/m001/output"; os.makedirs(SUB, exist_ok=True)
T0 = time.time()
log = lambda m: print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
bst = lgb.Booster(model_file="artifacts/lgbm_m001.txt")
FEATURES = bst.feature_name()

s1 = rd(f"{T}/test_source1.tsv").select("entity_id", "country")
parts = []
for f in sorted(os.listdir("artifacts_test")):
    if f.startswith("pairs__"):
        P = pl.read_parquet(f"artifacts_test/{f}", columns=["s1", "a"] + FEATURES)
        parts.append(P.select("s1", "a").with_columns(p=pl.Series(bst.predict(P.select(FEATURES).to_numpy().astype(np.float32)).astype(np.float32))))
        log(f"scored {f}: {P.height:,} pairs")
S = pl.concat(parts)
assert S.select(pl.struct("s1", "a").is_duplicated().any()).item() is False, "duplicate candidate pairs"

# one-owner + margin decoding: each aux goes to its best-scoring S1 if p >= TAU and p - second_best_p >= DELTA
X = S.with_columns(r=pl.col("p").rank("ordinal", descending=True).over("a"))
best = (X.filter(pl.col("r") == 1)
         .join(X.filter(pl.col("r") == 2).select("a", p2="p"), on="a", how="left").with_columns(pl.col("p2").fill_null(0.0))
         .filter((pl.col("p") >= TAU) & (pl.col("p") - pl.col("p2") >= DELTA)))


def write(pairs, col, path):
    lists = pairs.group_by("s1").agg(pl.col("a").sort().str.join(",").alias(col))
    out = (s1.select(pl.col("entity_id").alias("source1_entity_id"))
             .join(lists.rename({"s1": "source1_entity_id"}), on="source1_entity_id", how="left")
             .with_columns(pl.col(col).fill_null("")))
    out.write_csv(path, separator="\t", quote_style="never")
    return out


write(best.select("s1", "a"), "matched_entity_ids", f"{SUB}/matching_results.tsv")
write(S.select("s1", "a"), "candidate_entity_ids", f"{SUB}/candidate_pairs.tsv")

# diagnostics by country (compare with holdout: 3.31 predicted per S1, 3.46 true per S1, ~95% of S1 with >=1 match)
stats = (s1.join(best.group_by("s1").agg(k=pl.len()).rename({"s1": "entity_id"}), on="entity_id", how="left")
           .join(S.group_by("s1").agg(n=pl.len()).rename({"s1": "entity_id"}), on="entity_id", how="left")
           .with_columns(pl.col("k").fill_null(0), pl.col("n").fill_null(0))
           .group_by("country").agg(s1=pl.len(), cand_per_s1=pl.col("n").mean(), pred_per_s1=pl.col("k").mean(),
                                    pred_empty_pct=(pl.col("k") == 0).mean() * 100).sort("country"))
print(stats)
log(f"wrote {SUB}: {best.height:,} predicted matches, {S.height:,} candidate pairs for {s1.height:,} S1")
r = subprocess.run([sys.executable, "/path/to/Entity/student_resource/utils/validate_submission.py",
                    "--matching", f"{SUB}/matching_results.tsv", "--candidate", f"{SUB}/candidate_pairs.tsv",
                    "--test-dir", T, "--check-ids"], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-2000:])
