"""B005 evaluation on the frozen holdout sample: fine-tuned e5 dense retrieval alone and added to the best lexical combos."""
import os, sys, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample, COUNTRIES, W
TAG = sys.argv[1] if len(sys.argv) > 1 else "e5b_dev_v1"
B002 = "/path/to/Entity/experiments/b002_combined/artifacts_n20000"
B003 = "/path/to/Entity/experiments/b003_reverse_all/artifacts"
DN = f"artifacts/{TAG}"
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(240); pl.Config.set_fmt_str_lengths(60)
s1, aux, edges, split = load()
hold = stratified_sample(split, "holdout", 20000, seed=0)
ids = hold.select(pl.col("entity_id").alias("s1"))
truth = (edges.join(ids, on="s1").join(aux.select(pl.col("entity_id").alias("a"), "src", "native", "empty_addr"), on="a")
              .join(hold.select(pl.col("entity_id").alias("s1"), "country"), on="s1"))
rd = lambda fs: pl.concat([pl.read_parquet(f).select("s1", "a", "rank") for f in fs if os.path.exists(f)]).join(ids, on="s1", how="semi")
FW = {v: rd([f"{B002}/fwd__{v}__{c}__{s}.parquet" for c in COUNTRIES for s in ["S2", "S3"]]) for v in ["name_norm", "addr_raw", "name_skel_native"]}
RV = {v: rd([f"{B003}/rev__{v}__{c}.parquet" for c in COUNTRIES]) for v in ["name_norm", "addr_raw", "name_skel_native"]}
FW["dense"] = rd([f"{DN}/dense_fwd__{c}__{s}.parquet" for c in COUNTRIES for s in ["S2", "S3"]])
RV["dense"] = rd([f"{DN}/dense_rev__{c}.parquet" for c in COUNTRIES])

def cands(f, r):
    return pl.concat([FW[v].filter(pl.col("rank") <= k).select("s1", "a") for v, k in f.items() if k > 0]
                     + [RV[v].filter(pl.col("rank") <= k).select("s1", "a") for v, k in r.items() if k > 0]).unique()

def score(label, C):
    hit = truth.join(C.with_columns(f=pl.lit(True)), on=["s1", "a"], how="left").with_columns(found=pl.col("f").fill_null(False))
    per = (hold.select(pl.col("entity_id").alias("s1"), "country", "card").join(C.group_by("s1").agg(n=pl.len()), on="s1", how="left")
               .join(hit.group_by("s1").agg(t=pl.col("found").sum()), on="s1", how="left").with_columns(pl.col("n").fill_null(0), pl.col("t").fill_null(0))
               .with_columns(f=pl.when(pl.col("card") == 0).then(1.0).otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t"))))))
    r = {"variant": label}
    for c in COUNTRIES:
        r[f"cand_{c}"] = per.filter(pl.col("country") == c)["n"].mean(); r[f"oracle_{c}"] = per.filter(pl.col("country") == c)["f"].mean()
    r["cand"] = sum(W[c] * r[f"cand_{c}"] for c in COUNTRIES); r["oracle"] = sum(W[c] * r[f"oracle_{c}"] for c in COUNTRIES)
    hi = hit.filter(pl.col("country") == "India")
    r["IN_native_recall"] = hi.filter(pl.col("native"))["found"].mean() * 100
    r["empty_addr_recall"] = hit.filter(pl.col("empty_addr"))["found"].mean() * 100
    return r, hit

rows, hits = [], {}
def run(label, f, r):
    row, hit = score(label, cands(f, r)); rows.append(row); hits[label] = hit
for k in [3, 5, 10, 20]:
    run(f"dense only fwd K{k}", {"dense": k}, {})
    run(f"dense only fwd K{k} + dense rev1", {"dense": k}, {"dense": 1})
LEX = lambda K, R: ({"name_norm": K, "addr_raw": K, "name_skel_native": 1}, {"name_norm": R, "addr_raw": R, "name_skel_native": R})
for K, R in [(5, 2), (7, 2), (10, 2)]:
    f, r = LEX(K, R)
    run(f"lexical K{K} rev{R}", f, r)
    for dk, dr in [(1, 0), (2, 0), (3, 0), (5, 0), (0, 1), (2, 1), (3, 1)]:
        run(f"lexical K{K} rev{R} + dense fwd{dk} rev{dr}", {**f, "dense": dk}, {**r, "dense": dr})
T = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(4)); T.write_csv(f"{DN}/b005_results.csv")
print(T.select("variant", "cand", "oracle", "cand_US", "oracle_US", "cand_India", "oracle_India", "IN_native_recall", "empty_addr_recall"))
base, plus = hits["lexical K10 rev2"], hits["lexical K10 rev2 + dense fwd3 rev1"]
cmp = base.select("s1", "a", "country", "src", "native", "empty_addr", f0="found").join(plus.select("s1", "a", f1="found"), on=["s1", "a"])
print("\nlexical K10 rev2 misses:", cmp.filter(~pl.col("f0")).height, "| recovered by + dense fwd3 rev1:", cmp.filter(~pl.col("f0") & pl.col("f1")).height)
print(cmp.filter(~pl.col("f0")).group_by("country", "native", "empty_addr").agg(missed=pl.len(), recovered=pl.col("f1").sum()).sort("missed", descending=True))
ex = (cmp.filter(~pl.col("f0") & pl.col("f1")).sample(10, seed=1)
         .join(s1.select(pl.col("entity_id").alias("s1"), n1="business_name", a1="business_address"), on="s1")
         .join(aux.select(pl.col("entity_id").alias("a"), n2="business_name", a2="business_address"), on="a"))
print(ex.select("n1", "n2", "a1", "a2"))
