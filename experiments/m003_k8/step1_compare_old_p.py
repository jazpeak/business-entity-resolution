"""Step 1: compare M001 holdoutA OOF2 p with final-model in-sample p."""
import hashlib, json, os, sys
import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT = "/path/to/Entity"
M1 = f"{ROOT}/experiments/m001_pipeline/artifacts"
OUT = "artifacts"
os.makedirs(OUT, exist_ok=True)
model = lgb.Booster(model_file=f"{M1}/lgbm_m001.txt")
features = model.feature_name()

parts = []
for country in ["US", "India"]:
    p = pl.read_parquet(f"{M1}/pairs__{country}.parquet", columns=["s1", "a", "label", "part"] + features)
    p = p.filter(pl.col("part") == "holdoutA").with_columns(country=pl.lit(country))
    parts.append(p)
P = pl.concat(parts).with_columns(
    fold=pl.col("s1").map_elements(
        lambda x: ["A0", "A1a", "A1b"][int(hashlib.sha1(x.encode()).hexdigest()[16:24], 16) % 3],
        return_dtype=pl.Utf8))
P = P.filter(pl.col("fold").is_in(["A0", "A1a"]))
old = pl.read_parquet(f"{M1}/scored_pairs.parquet", columns=["s1", "a", "p"]).rename({"p": "p_old_oof2"})
P = P.join(old, on=["s1", "a"], how="left", validate="1:1")
assert P["p_old_oof2"].null_count() == 0
pin = model.predict(P.select(features).to_numpy().astype(np.float32)).astype(np.float32)
R = P.select("s1", "a", "label", "country", "fold", "p_old_oof2").with_columns(
    p_old_final_in_sample=pl.Series(pin))
R.write_parquet(f"{OUT}/step1_old_p_A0_A1a.parquet")

Q = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
rows = []
for fold in ["A0", "A1a"]:
    for label_name, label in [("all", None), ("negative", 0), ("positive", 1)]:
        x = R.filter(pl.col("fold") == fold)
        if label is not None: x = x.filter(pl.col("label") == label)
        y = x["label"].to_numpy(); unique = np.unique(y).size == 2
        for name in ["p_old_oof2", "p_old_final_in_sample"]:
            z = x[name].to_numpy()
            row = {"fold": fold, "label_group": label_name, "version": name, "count": len(z),
                   "mean": float(z.mean()), "std": float(z.std()),
                   "frac_gt_0.5": float((z > .5).mean()), "frac_gt_0.6": float((z > .6).mean()),
                   "log_loss": float(log_loss(y, z, labels=[0, 1])) if unique else None,
                   "roc_auc": float(roc_auc_score(y, z)) if unique else None,
                   "average_precision": float(average_precision_score(y, z)) if unique else None}
            row.update({f"q{q:g}": float(np.quantile(z, q)) for q in Q})
            rows.append(row)
pl.DataFrame(rows).write_csv(f"{OUT}/step1_aggregate.csv")

paired = []
for fold in ["A0", "A1a"]:
    x = R.filter(pl.col("fold") == fold)
    a, b = x["p_old_oof2"].to_numpy(), x["p_old_final_in_sample"].to_numpy()
    d = np.abs(a - b)
    paired.append({"fold": fold, "count": len(d), "mad": float(d.mean()), "median_abs_diff": float(np.median(d)),
                   "p95_abs_diff": float(np.quantile(d, .95)), "p99_abs_diff": float(np.quantile(d, .99)),
                   "max_abs_diff": float(d.max()), "pearson": float(pearsonr(a, b).statistic),
                   "spearman": float(spearmanr(a, b).statistic),
                   "frac_abs_gt_0.01": float((d > .01).mean()), "frac_abs_gt_0.05": float((d > .05).mean()),
                   "frac_abs_gt_0.10": float((d > .10).mean())})
pl.DataFrame(paired).write_csv(f"{OUT}/step1_paired.csv")
print(pl.read_csv(f"{OUT}/step1_paired.csv"))
print(pl.read_csv(f"{OUT}/step1_aggregate.csv").select(
    "fold", "label_group", "version", "count", "mean", "std", "frac_gt_0.5", "frac_gt_0.6", "log_loss", "roc_auc", "average_precision"))
