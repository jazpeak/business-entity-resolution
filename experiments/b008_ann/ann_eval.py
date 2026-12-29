"""B008: approximate nearest-neighbour (FAISS) dense blocking vs the exact brute-force search of B005.

Reuses the B005 embeddings (fine-tuned e5, L2-normalised, so inner product = cosine). For every index config:
  forward  holdout-sample S1 -> aux of each source (top-k),
  reverse  EVERY train aux of the country -> all S1 of the country (top-1),
and reports: share of the exact top-k recovered, fraction of the index a query scans, build time, queries/s, and the
oracle F0.5 of the dense blocking configs (with and without a per-S1 cap on reverse candidates).
"""
import os, sys, time
import numpy as np
import polars as pl
import faiss

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample, COUNTRIES, W  # noqa: E402

EMB = "/path/to/Entity/experiments/b005_dense/artifacts/e5b_dev_v1"
OUT = "artifacts"; os.makedirs(OUT, exist_ok=True)
faiss.omp_set_num_threads(16)
RES = faiss.StandardGpuResources()
CO = faiss.GpuClonerOptions(); CO.useFloat16 = True          # needed for PQ96 lookup tables on GPU
T0 = time.time()
def log(msg):
    print(f"[{time.time()-T0:7.0f}s] {msg}", flush=True)
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(240)

FACTORIES = {  # factory -> nprobe values searched on the SAME built index (IVF lists scanned per query)
    "IVF{nl},Flat": [8, 32, 64],
    "IVF{nl},PQ96": [32],      # 96 bytes/vector instead of 1,536: the billion-scale memory story
}
CONFIGS = [(("IVF-Flat" if "Flat" in f else "IVF-PQ96") + f" nprobe{p}", f, p) for f, ps in FACTORIES.items() for p in ps]

s1, aux, edges, split = load()
hold = stratified_sample(split, "holdout", 20000, seed=0)
truth = edges.join(hold.select(pl.col("entity_id").alias("s1")), on="s1")


def nlist_for(n):                       # ~4*sqrt(n) inverted lists, power of two
    return int(2 ** round(np.log2(4 * np.sqrt(n))))


_CACHE = {}
def build(X, factory, nprobe, key):
    """Builds (once per key+factory) and returns the index set to `nprobe`; build time is reported on first build only."""
    nl = nlist_for(len(X)); tb = 0.0
    if (key, factory) not in _CACHE:
        _CACHE.clear()                                   # keep memory bounded: one index at a time
        cpu = faiss.index_factory(X.shape[1], factory.format(nl=nl), faiss.METRIC_INNER_PRODUCT)
        idx = faiss.index_cpu_to_gpu(RES, 0, cpu, CO)                # train, add and search on the GPU
        t = time.time()
        train = X[np.random.default_rng(0).choice(len(X), size=min(len(X), 50 * nl), replace=False)]
        idx.train(train); idx.add(X); tb = time.time() - t
        log(f"built {factory.format(nl=nl)} on {key}: {len(X):,} vectors in {tb:.0f}s")
        _CACHE[(key, factory)] = (idx, tb)
    idx, tb0 = _CACHE[(key, factory)]
    faiss.GpuParameterSpace().set_index_parameter(idx, "nprobe", nprobe)
    return idx, tb0, nprobe / nl


def search(idx, Q, k, chunk=500_000):
    t = time.time(); Ds, Is = [], []
    for i in range(0, len(Q), chunk):
        D, I = idx.search(Q[i:i + chunk], k); Ds.append(D); Is.append(I)
    return np.concatenate(Ds), np.concatenate(Is), time.time() - t


rows, results = [], {}
for c in COUNTRIES:
    S1c = s1.filter(pl.col("country") == c)
    A = aux.filter(pl.col("country") == c)                              # same order as B005 embedding files
    log(f"loading embeddings {c}")
    E_s1 = np.load(f"{EMB}/emb_s1__{c}.npy").astype(np.float32)
    E_aux = np.load(f"{EMB}/emb_aux__{c}.npy").astype(np.float32)
    assert len(E_s1) == S1c.height and len(E_aux) == A.height
    pos = {e: i for i, e in enumerate(S1c["entity_id"].to_list())}
    q_ids = hold.filter(pl.col("country") == c)["entity_id"]
    Q = E_s1[np.array([pos[e] for e in q_ids.to_list()])]
    exact_f = {src: pl.read_parquet(f"{EMB}/dense_fwd__{c}__{src}.parquet") for src in ["S2", "S3"]}
    exact_r = pl.read_parquet(f"{EMB}/dense_rev__{c}.parquet").filter(pl.col("rank") == 1)
    fw_by_cfg = {n: [] for n, _, _ in CONFIGS}
    for src in ["S2", "S3"]:
        m = (A["src"] == src).to_numpy(); ids = A.filter(pl.col("src") == src)["entity_id"]; Xs = E_aux[m]
        for name, factory, nprobe in CONFIGS:
            idx, tb, frac = build(Xs, factory, nprobe, f"{c}_{src}")
            D, I, ts = search(idx, Q, 10)
            fw = pl.DataFrame({"s1": np.repeat(q_ids.to_numpy(), 10), "a": ids.gather(np.clip(I.ravel(), 0, None)),
                               "rank": np.tile(np.arange(1, 11, dtype=np.int32), len(I)), "score": D.ravel()}).filter(pl.Series(I.ravel() >= 0))
            fw_by_cfg[name].append(fw)
            for k in [3, 5, 10]:
                ex = exact_f[src].filter(pl.col("rank") <= k).select("s1", "a")
                got = fw.filter(pl.col("rank") <= k).select("s1", "a")
                if k == 3: log(f"forward {c} {src} {name}: exact top3 recovered {got.join(ex, on=['s1', 'a'], how='semi').height / ex.height:.4f}")
                rows.append({"country": c, "config": name, "search": f"forward {src} top{k}", "exact_recovered": got.join(ex, on=["s1", "a"], how="semi").height / ex.height,
                             "index_fraction_scanned": frac, "build_s": tb, "queries_per_s": len(Q) / ts})
        del Xs
    # reverse: every aux -> all S1 of the country, top-1
    for name, factory, nprobe in CONFIGS:
        idx, tb, frac = build(E_s1, factory, nprobe, f"{c}_s1")
        D, I, ts = search(idx, E_aux, 1)
        rv = pl.DataFrame({"a": A["entity_id"], "s1": S1c["entity_id"].gather(np.clip(I[:, 0], 0, None)), "score": D[:, 0]}).filter(pl.Series(I[:, 0] >= 0))
        agree = rv.join(exact_r.select("a", "s1"), on=["a", "s1"], how="semi").height / exact_r.height
        rows.append({"country": c, "config": name, "search": "reverse all aux top1", "exact_recovered": agree,
                     "index_fraction_scanned": frac, "build_s": tb, "queries_per_s": len(E_aux) / ts})
        log(f"reverse {c} {name}: exact top1 recovered {agree:.4f}, {len(E_aux)/ts:,.0f} queries/s")
        results[(c, name)] = (pl.concat(fw_by_cfg[name]), rv)
    _CACHE.clear()
    results[(c, "exact")] = (pl.concat([exact_f[s] for s in ["S2", "S3"]]), exact_r.select("a", "s1", "score"))
    del E_aux, E_s1

R = pl.DataFrame(rows)
R.write_csv(f"{OUT}/ann_recall.csv")
print(R.with_columns(pl.col(pl.Float64).round(4)))


def oracle(label, fk, rk, cap=None, cfg="exact"):
    parts = []
    for c in COUNTRIES:
        fw, rv = results[(c, cfg)]
        parts.append(fw.filter(pl.col("rank") <= fk).select("s1", "a"))
        if rk:
            r = rv.join(hold.select(pl.col("entity_id").alias("s1")), on="s1", how="semi")
            if cap:   # keep at most `cap` reverse-proposed records per S1 (highest similarity first) -> removes hub S1
                r = r.with_columns(rr=pl.col("score").rank("ordinal", descending=True).over("s1")).filter(pl.col("rr") <= cap)
            parts.append(r.select("s1", "a"))
    C = pl.concat(parts).unique()
    per = (hold.select(pl.col("entity_id").alias("s1"), "country", "card").join(C.group_by("s1").agg(n=pl.len()), on="s1", how="left")
               .join(truth.join(C, on=["s1", "a"], how="semi").group_by("s1").agg(t=pl.len()), on="s1", how="left")
               .with_columns(pl.col("n").fill_null(0), pl.col("t").fill_null(0))
               .with_columns(f=pl.when(pl.col("card") == 0).then(1.0).otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t"))))))
    r = {"index": cfg, "blocking": label}
    for c in COUNTRIES:
        pc = per.filter(pl.col("country") == c); r[f"cand_{c}"], r[f"oracle_{c}"] = pc["n"].mean(), pc["f"].mean()
    r["cand"] = sum(W[c] * r[f"cand_{c}"] for c in COUNTRIES); r["oracle"] = sum(W[c] * r[f"oracle_{c}"] for c in COUNTRIES)
    r["p99"], r["max"] = per["n"].quantile(0.99), per["n"].max()
    return r


orows = []
for cfg in ["exact"] + [n for n, _, _ in CONFIGS]:
    for label, fk, rk, cap in [("fwd top3/src + rev1", 3, 1, None), ("fwd top3/src + rev1 cap10", 3, 1, 10),
                               ("fwd top5/src", 5, 0, None), ("fwd top10/src + rev1", 10, 1, None), ("fwd top10/src + rev1 cap10", 10, 1, 10)]:
        orows.append(oracle(label, fk, rk, cap, cfg))
O = pl.DataFrame(orows)
O.write_csv(f"{OUT}/ann_oracle.csv")
print(O.select("index", "blocking", "cand", "p99", "max", "oracle", "oracle_US", "oracle_India").with_columns(pl.col(pl.Float64).round(4)))
