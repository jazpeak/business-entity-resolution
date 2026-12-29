"""Recreate the teammate's B2 blocker (4 forward streams top-20  U  reverse aux->S1 top-1 per channel) and measure its oracle
on (a) the full train index (test-like density) and (b) a ~20% 'world' index built like their validation index.

Recall/oracle are exact for the 40k sample: a true edge (s, a) is recovered by reverse search iff s is a's top-1 S1, so only the
sample's true-match aux need a reverse query.  Reverse candidate VOLUME is estimated from a random aux sample (full index only).
"""
import os, time, numpy as np, polars as pl
from b001_lib import topk_search

D = "/path/to/Entity/student_resource/dataset/train"; N = 20000; SEED = 0; W = {"US": 0.6, "India": 0.4}
FULL, WORLD = "artifacts_n20000", "artifacts_world"
OUT = "artifacts_b2"; os.makedirs(OUT, exist_ok=True)
CH = {"name": ("business_name", (3, 5)), "addr": ("business_address", (3, 3))}
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")

s1 = rd(f"{D}/train_source1.tsv")
aux = pl.concat([rd(f"{D}/train_source2.tsv").with_columns(src=pl.lit("S2")), rd(f"{D}/train_source3.tsv").with_columns(src=pl.lit("S3"))])
gt = rd(f"{D}/train_ground_truth.tsv")
edges = (gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
           .filter(pl.col("matched_entity_ids") != "").rename({"source1_entity_id": "s1", "matched_entity_ids": "a"}))
card = gt.select(pl.col("source1_entity_id").alias("entity_id"), card=pl.when(pl.col("matched_entity_ids") == "").then(0)
                 .otherwise(pl.col("matched_entity_ids").str.split(",").list.len()))
s1c = s1.join(card, on="entity_id").with_columns(cbin=pl.col("card").clip(0, 7))
quota = s1c.group_by("country", "cbin").len().with_columns(q=(pl.col("len") / pl.col("len").sum().over("country") * N).round().cast(pl.Int64))
sample = (s1c.sample(fraction=1.0, shuffle=True, seed=SEED).with_columns(r=pl.int_range(pl.len()).over("country", "cbin"))
             .join(quota.select("country", "cbin", "q"), on=["country", "cbin"]).filter(pl.col("r") < pl.col("q")))
# identical world construction to world_density_check.py
others = s1c.join(sample.select("entity_id"), on="entity_id", how="anti")
world = [sample.select("entity_id", "country")]
for c in ["US", "India"]:
    n_need = int(0.2 * s1c.filter(pl.col("country") == c).height) - sample.filter(pl.col("country") == c).height
    world.append(others.filter(pl.col("country") == c).sample(n_need, seed=2).select("entity_id", "country"))
world = pl.concat(world)
truth = edges.join(sample.select(pl.col("entity_id").alias("s1"), "country"), on="s1")
true_aux = truth.join(aux.rename({"entity_id": "a"}), on="a")


def cached(path, fn):
    if os.path.exists(path):
        return pl.read_parquet(path)
    t = time.time(); df = fn(); df.write_parquet(path); print(f"  {os.path.basename(path)} {time.time()-t:.0f}s", flush=True); return df


def reverse_top1(queries, s1_pool, ch):
    field, ng = CH[ch]
    r, c, v, k = topk_search(queries[field].to_list(), s1_pool[field].to_list(), "raw", ng, k=1)
    return pl.DataFrame({"a": queries["a"].gather(r), "s1_top": s1_pool["entity_id"].gather(c)})


# ---- reverse recall: sample's true-match aux vs all S1 (full) / world S1 (world)
REV = {}
for setting, pool_ids in [("full", s1.select("entity_id")), ("world", world.select("entity_id"))]:
    parts = []
    for c in ["US", "India"]:
        pool = s1.join(pool_ids, on="entity_id", how="semi").filter(pl.col("country") == c)
        q = true_aux.filter(pl.col("country") == c).unique("a")
        for ch in CH:
            parts.append(cached(f"{OUT}/rev_true_{setting}_{ch}_{c}.parquet", lambda: reverse_top1(q, pool, ch)))
    REV[setting] = pl.concat(parts).unique()


def evaluate(label, fwd_dir, K, setting, add_rev):
    C = pl.concat([pl.read_parquet(f"{fwd_dir}/{f}").filter(pl.col("rank") <= K).select("s1", "a")
                   for f in os.listdir(fwd_dir) if f.startswith(("name_raw__", "addr_raw__"))]).unique()
    hit = truth.join(C.with_columns(found=pl.lit(True)), on=["s1", "a"], how="left").with_columns(pl.col("found").fill_null(False))
    if add_rev:
        rev_hit = REV[setting].rename({"s1_top": "s1"}).with_columns(rev=pl.lit(True))
        hit = hit.join(rev_hit, on=["s1", "a"], how="left").with_columns(found=pl.col("found") | pl.col("rev").fill_null(False)).drop("rev")
    per = (sample.select(pl.col("entity_id").alias("s1"), "country", "card").join(hit.group_by("s1").agg(t=pl.col("found").sum()), on="s1", how="left")
           .join(C.group_by("s1").agg(n=pl.len()), on="s1", how="left").with_columns(pl.col("t").fill_null(0), pl.col("n").fill_null(0))
           .with_columns(f=pl.when(pl.col("card") == 0).then(1.0).otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t"))))))
    r = {"setting": setting, "variant": label}
    for c in W:
        r[f"recall_{c}"] = hit.filter(pl.col("country") == c)["found"].mean() * 100
        r[f"oracle_{c}"] = per.filter(pl.col("country") == c)["f"].mean()
        r[f"fwd_cand_{c}"] = per.filter(pl.col("country") == c)["n"].mean()
    r["recall"] = sum(W[c] * r[f"recall_{c}"] for c in W); r["oracle"] = sum(W[c] * r[f"oracle_{c}"] for c in W)
    r["fwd_cand"] = sum(W[c] * r[f"fwd_cand_{c}"] for c in W)
    return r


rows = []
for setting, d in [("full", FULL), ("world", WORLD)]:
    for K in [10, 20]:
        rows.append(evaluate(f"forward K{K}", d, K, setting, False))
        rows.append(evaluate(f"forward K{K} + reverse top1 ", d, K, setting, True))

# ---- reverse candidate volume on the full index: random aux -> top-1 S1 -> is the pair new vs that S1's forward K20?
extra = {}
for c in ["US", "India"]:
    pool = s1.filter(pl.col("country") == c)
    qa = aux.filter(pl.col("country") == c).sample(20000, seed=5).rename({"entity_id": "a"})
    rev = pl.concat([cached(f"{OUT}/rev_rand_{ch}_{c}.parquet", lambda: reverse_top1(qa, pool, ch)).with_columns(ch=pl.lit(ch)) for ch in CH])
    tops = pool.join(rev.select(pl.col("s1_top").alias("entity_id")).unique(), on="entity_id", how="semi")
    fwd = []
    for ch in CH:
        field, ng = CH[ch]
        for src in ["S2", "S3"]:
            d = aux.filter((pl.col("country") == c) & (pl.col("src") == src))
            def run():
                r_, c_, v_, k_ = topk_search(tops[field].to_list(), d[field].to_list(), "raw", ng, k=20)
                return pl.DataFrame({"s1": tops["entity_id"].gather(r_), "a": d["entity_id"].gather(c_), "rank": k_})
            fwd.append(cached(f"{OUT}/fwd_for_revtops_{ch}_{c}_{src}.parquet", run))
    fwd = pl.concat(fwd)
    pairs = rev.select(pl.col("s1_top").alias("s1"), "a").unique()                     # distinct reverse pairs per aux
    n_aux, n_s1 = aux.filter(pl.col("country") == c).height, pool.height
    for K in [10, 20]:
        fk = fwd.filter(pl.col("rank") <= K).select("s1", "a").unique().with_columns(infwd=pl.lit(True))
        new = pairs.join(fk, on=["s1", "a"], how="left").filter(pl.col("infwd").is_null())
        extra[(c, K)] = new.height / qa.height * n_aux / n_s1                          # new pairs per S1 (scaled)
        print(f"{c}: reverse pairs per aux {pairs.height/qa.height:.3f}, new vs forward K{K} {new.height/qa.height:.3f} "
              f"-> +{extra[(c, K)]:.2f} candidates per S1")

T = pl.DataFrame(rows).with_columns(
    cand_est=pl.when(pl.col("variant").str.contains("reverse") & pl.col("variant").str.starts_with("forward K20") & (pl.col("setting") == "full"))
               .then(pl.col("fwd_cand") + sum(W[c] * extra[(c, 20)] for c in W))
               .when(pl.col("variant").str.contains("reverse") & pl.col("variant").str.starts_with("forward K10") & (pl.col("setting") == "full"))
               .then(pl.col("fwd_cand") + sum(W[c] * extra[(c, 10)] for c in W))
               .when(pl.col("variant").str.contains("reverse")).then(None).otherwise(pl.col("fwd_cand")))
pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(250)
print(T.select("setting", "variant", "cand_est", "recall", "oracle", "oracle_US", "oracle_India").with_columns(pl.col(pl.Float64).round(4)))
T.write_csv(f"{OUT}/b2_results.csv")
print("note: cand_est for reverse rows adds the estimated new reverse pairs at K20 (full index only; world rows show forward-only volume)")
