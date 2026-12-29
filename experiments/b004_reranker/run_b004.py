"""B003 exact union curves + B004 learned re-ranker.

Train: dev-split sample (20k US + 20k India). Evaluate: frozen holdout sample (= B002 sample). Full-density indexes throughout;
reverse candidates are exact (every train aux was reverse-searched in B003)."""
import os, sys, time
import numpy as np
import polars as pl
import lightgbm as lgb

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample, COUNTRIES, W  # noqa: E402
from pool import forward_frames, reverse_frames, build_pool, add_text_features, FEATURES, B003  # noqa: E402

ART = "artifacts"; os.makedirs(ART, exist_ok=True)
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(240); pl.Config.set_fmt_str_lengths(50)
s1, aux, edges, split = load()
hold = stratified_sample(split, "holdout", 20000, seed=0)
dev = pl.concat([pl.read_parquet(f"{B003}/sample__dev__{c}.parquet") for c in COUNTRIES])
REVF = reverse_frames(COUNTRIES)


def pool_for(name, sample):
    path = f"{ART}/pool_{name}.parquet"
    if os.path.exists(path):
        return pl.read_parquet(path)
    t = time.time()
    P = add_text_features(build_pool(sample, forward_frames(name, COUNTRIES), REVF, s1, aux, edges))
    P.write_parquet(path); print(f"pool {name}: {P.height:,} pairs, {P['label'].sum():,} positives, {time.time()-t:.0f}s", flush=True)
    return P


def oracle(sel, sample):
    """sel: DataFrame(s1, a, label) of kept candidates. Returns train-weighted cand/S1, edge recall, oracle F0.5 (+ per country)."""
    per = (sample.select(pl.col("entity_id").alias("s1"), "country", "card")
                 .join(sel.group_by("s1").agg(n=pl.len(), t=pl.col("label").sum()), on="s1", how="left")
                 .with_columns(pl.col("n").fill_null(0), pl.col("t").fill_null(0))
                 .with_columns(f=pl.when(pl.col("card") == 0).then(1.0)
                                  .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t"))))))
    r = {}
    for c in COUNTRIES:
        pc = per.filter(pl.col("country") == c)
        r[f"cand_{c}"], r[f"oracle_{c}"], r[f"recall_{c}"] = pc["n"].mean(), pc["f"].mean(), pc["t"].sum() / pc["card"].sum() * 100
    for m in ["cand", "oracle", "recall"]:
        r[m] = sum(W[c] * r[f"{m}_{c}"] for c in COUNTRIES)
    r["cand_p95"] = per["n"].quantile(0.95)
    return r


H = pool_for("holdout", hold)
Dv = pool_for("dev", dev)

# ---------- B003: exact union curves (forward K per channel + skel k1 + reverse top-r, all 3 reverse channels)
rows = []
for K in [2, 3, 5, 7, 10, 15, 20]:
    for r in [0, 1, 2, 3]:
        m = ((pl.col("rank_name_norm") <= K) | (pl.col("rank_addr_raw") <= K) | (pl.col("rank_name_skel_native") <= 1)
             | pl.min_horizontal([pl.col(f"rev_rank_{ch}") for ch in ["name_norm", "addr_raw", "name_skel_native"]]) <= r)
        rows.append({"policy": f"union fwd K{K} + rev top{r}", **oracle(H.filter(m).select("s1", "a", "label"), hold)})
U = pl.DataFrame(rows)
U.write_csv(f"{ART}/b003_union_curves.csv")
print("\n=== B003 exact union curves (holdout) ===")
print(U.select("policy", "cand", "cand_p95", "recall", "oracle", "cand_US", "oracle_US", "cand_India", "oracle_India").with_columns(pl.col(pl.Float64).round(4)))

# ---------- B004: learned re-ranker, trained on dev pool
rng = np.random.default_rng(0)
dev_ids = Dv["s1"].unique().to_list()
va_ids = set(rng.choice(dev_ids, size=len(dev_ids) // 10, replace=False).tolist())
is_va = Dv["s1"].is_in(list(va_ids)).to_numpy()
X, y = Dv.select(FEATURES).to_numpy().astype(np.float32), Dv["label"].to_numpy()
params = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=48, verbose=-1, seed=0)
t = time.time()
bst = lgb.train(params, lgb.Dataset(X[~is_va], y[~is_va], feature_name=FEATURES), num_boost_round=3000,
                valid_sets=[lgb.Dataset(X[is_va], y[is_va])], callbacks=[lgb.early_stopping(100, verbose=False)])
bst.save_model(f"{ART}/reranker.txt")
print(f"\nre-ranker trained: {bst.best_iteration} trees, {time.time()-t:.0f}s")
imp = pl.DataFrame({"feature": FEATURES, "gain": bst.feature_importance("gain")}).sort("gain", descending=True)
print(imp.head(15))

H = H.with_columns(p=pl.Series(bst.predict(H.select(FEATURES).to_numpy().astype(np.float32), num_iteration=bst.best_iteration)))
H = H.with_columns(prank=pl.col("p").rank("ordinal", descending=True).over("s1"))
rows = []
for N in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]:
    rows.append({"policy": f"rerank top-{N}", **oracle(H.filter(pl.col("prank") <= N).select("s1", "a", "label"), hold)})
for tau in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]:
    for cap in [10, 20, 40]:
        rows.append({"policy": f"rerank p>={tau} cap{cap}",
                     **oracle(H.filter((pl.col("p") >= tau) & (pl.col("prank") <= cap)).select("s1", "a", "label"), hold)})
Rr = pl.DataFrame(rows)
Rr.write_csv(f"{ART}/b004_rerank_curves.csv")
print("\n=== B004 re-ranker policies (holdout) ===")
print(Rr.select("policy", "cand", "cand_p95", "recall", "oracle", "cand_US", "oracle_US", "cand_India", "oracle_India").with_columns(pl.col(pl.Float64).round(4)))
H.select("s1", "a", "label", "p", "prank", "country").write_parquet(f"{ART}/holdout_scored.parquet")
