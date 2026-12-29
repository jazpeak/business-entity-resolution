"""Generates b002_combined.ipynb (notebook source kept reviewable as plain Python)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# B002 — Combining blocking improvements on the frozen holdout

Combines the three wins found so far and sweeps the candidate budget to find the best **oracle F0.5 per candidate**:
1. **Preprocessing** (B001): normalized (or transliterated) names, *raw* addresses.
2. **Native-script skeleton** stream (B001): S1 skeleton → skeleton index of native-script aux names only.
3. **Reverse search** (teammate's B2 idea, B2 check): every S2/S3 record queries *all* S1 and proposes its top-k S1.

**Protocol (test-like, leak-free for blocking)**
* Queries: 20k US + 20k India S1 drawn (stratified by true-match cardinality) from the frozen **holdout** split
  `experiments/splits/s1_split_v1.tsv` (20% of train S1 by SHA-1 of entity_id; never used for design).
* Forward searches run against the **full** train S2/S3 index of the country; reverse searches against **all** train S1 of the country.
* Recall / oracle are exact for the sample: a true edge is recovered by reverse search iff its S1 is in the aux record's reverse top-k,
  so only the sample's true-match aux need a reverse query.
* Reverse candidate *volume* is estimated without bias from 10k random aux per country: for each, its reverse top-k S1 and whether
  that pair is already in that S1's forward candidates; new pairs are scaled by (#aux / #S1) of the country.
* Metrics as in B001: candidates/S1, edge recall, oracle macro F0.5 (per country and train-weighted 60% US / 40% India).
""")

code(r"""
import os, sys, time, numpy as np, polars as pl
import matplotlib.pyplot as plt
sys.path.insert(0, "/path/to/Entity/experiments/b001_native_script")
from b001_lib import topk_search, v_norm, v_translit, v_skel

D = "/path/to/Entity/student_resource/dataset/train"
SPLIT = "/path/to/Entity/experiments/splits/s1_split_v1.tsv"
N_PER_COUNTRY = int(os.environ.get("B002_N", 20_000))
N_RAND_AUX = int(os.environ.get("B002_RAND", 10_000))    # random aux per country for reverse-volume estimate
KMAX, REV_KMAX, SEED = 20, 2, 0
ART = f"artifacts_n{N_PER_COUNTRY}"; os.makedirs(ART, exist_ok=True)
W = {"US": 0.6, "India": 0.4}
COUNTRIES = ["US", "India"]
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(260); pl.Config.set_fmt_str_lengths(60)
""")

md("## 1. Data, holdout sample, random aux sample")
code(r"""
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
NONLATIN = r"[^\p{Latin}\p{Common}\p{Inherited}\s]"
s1 = rd(f"{D}/train_source1.tsv")
aux = pl.concat([rd(f"{D}/train_source2.tsv").with_columns(src=pl.lit("S2")),
                 rd(f"{D}/train_source3.tsv").with_columns(src=pl.lit("S3"))])
aux = aux.with_columns(native=pl.col("business_name").str.contains(NONLATIN), empty_addr=pl.col("business_address") == "")
gt = rd(f"{D}/train_ground_truth.tsv")
edges = (gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
           .filter(pl.col("matched_entity_ids") != "").rename({"source1_entity_id": "s1", "matched_entity_ids": "a"}))
split = pl.read_csv(SPLIT, separator="\t", schema_overrides={"source1_entity_id": pl.Utf8})
hold = split.filter(pl.col("split") == "holdout").with_columns(cbin=pl.col("card").clip(0, 7))
quota = hold.group_by("country", "cbin").len().with_columns(
    q=(pl.col("len") / pl.col("len").sum().over("country") * N_PER_COUNTRY).round().cast(pl.Int64))
sample = (hold.sample(fraction=1.0, shuffle=True, seed=SEED).with_columns(r=pl.int_range(pl.len()).over("country", "cbin"))
              .join(quota.select("country", "cbin", "q"), on=["country", "cbin"]).filter(pl.col("r") < pl.col("q"))
              .select(pl.col("source1_entity_id").alias("entity_id"), "country", "card"))
truth = (edges.join(sample.select(pl.col("entity_id").alias("s1"), "country"), on="s1")
              .join(aux.select(pl.col("entity_id").alias("a"), "src", "native", "empty_addr"), on="a"))
rand_aux = pl.concat([aux.filter(pl.col("country") == c).sample(N_RAND_AUX, seed=5) for c in COUNTRIES])
N_AUX = {c: aux.filter(pl.col("country") == c).height for c in COUNTRIES}
N_S1 = {c: s1.filter(pl.col("country") == c).height for c in COUNTRIES}
print(sample.group_by("country").agg(pl.len(), singleton_pct=(pl.col("card") == 0).mean() * 100, mean_card=pl.col("card").mean()))
print(truth.group_by("country", "src").agg(edges=pl.len(), native_pct=pl.col("native").mean() * 100).sort("country", "src"))
""")

md(r"""
## 2. Streams
Forward (S1 → aux, top-20 per country × source) and reverse (aux → all S1 of the country, top-2).
Views: `raw` lowercase; `norm` Latin accent-fold + punctuation strip; `translit` anyascii + clean; `skel` phonetic skeleton.
""")
code(r"""
FWD = {  # name -> (field, view, ngram, native-script aux only)
    "name_raw":         ("business_name",    "raw",      (3, 5), False),
    "addr_raw":         ("business_address", "raw",      (3, 3), False),
    "name_norm":        ("business_name",    "norm",     (3, 5), False),
    "name_translit":    ("business_name",    "translit", (3, 5), False),
    "name_skel_native": ("business_name",    "skel",     (3, 4), True),
}
REV = {  # name -> (field, view, ngram, query only native-script aux)
    "rev_name_norm":        ("business_name",    "norm",     (3, 5), False),
    "rev_name_translit":    ("business_name",    "translit", (3, 5), False),
    "rev_addr_raw":         ("business_address", "raw",      (3, 3), False),
    "rev_name_skel_native": ("business_name",    "skel",     (3, 4), True),
}

def cached(path, fn):
    if os.path.exists(path):
        return pl.read_parquet(path)
    t = time.time(); df = fn(); df.write_parquet(path)
    print(f"  {os.path.basename(path):45} {df.height:>9,} rows {time.time()-t:6.1f}s", flush=True)
    return df

def reverse(tag, name, queries, country):
    field, view, ng, native_only = REV[name]
    q = queries.filter(pl.col("native")) if native_only else queries
    pool = s1.filter(pl.col("country") == country)
    if q.height == 0:   # e.g. no native-script aux in the US
        return pl.DataFrame(schema={"a": pl.Utf8, "s1": pl.Utf8, "rank": pl.Int32, "score": pl.Float32, "country": pl.Utf8})
    def run():
        r, c, v, k = topk_search(q[field].to_list(), pool[field].to_list(), view, ng, k=REV_KMAX)
        return pl.DataFrame({"a": q["entity_id"].gather(r), "s1": pool["entity_id"].gather(c), "rank": k, "score": v})
    return cached(f"{ART}/{tag}__{name}__{country}.parquet", run).with_columns(country=pl.lit(country))

t0 = time.time()
RT, RR = {}, {}   # reverse on sample's true aux / on random aux
for name in REV:
    RT[name] = pl.concat([reverse("revtrue", name, aux.join(truth.filter(pl.col("country") == c).select(pl.col("a").alias("entity_id")).unique(),
                                                               on="entity_id", how="semi"), c) for c in COUNTRIES])
    RR[name] = pl.concat([reverse("revrand", name, rand_aux.filter(pl.col("country") == c), c) for c in COUNTRIES])

# forward queries = sample S1 + every S1 proposed by reverse search of the random aux (needed for the volume estimate)
tops = pl.concat([RR[n].select(pl.col("s1").alias("entity_id")) for n in REV]).unique()
fq = pl.concat([sample.select("entity_id"), tops]).unique().join(s1, on="entity_id")
print("forward queries per country:", fq.group_by("country").len().to_dicts())
S = {}
for name, (field, view, ng, native_only) in FWD.items():
    parts = []
    for c in COUNTRIES:
        q = fq.filter(pl.col("country") == c)
        for src in ["S2", "S3"]:
            d = aux.filter((pl.col("country") == c) & (pl.col("src") == src))
            if native_only:
                d = d.filter(pl.col("native"))
            if d.height == 0:
                continue
            def run():
                r, cc, v, k = topk_search(q[field].to_list(), d[field].to_list(), view, ng, k=KMAX)
                return pl.DataFrame({"s1": q["entity_id"].gather(r), "a": d["entity_id"].gather(cc), "rank": k, "score": v})
            parts.append(cached(f"{ART}/fwd__{name}__{c}__{src}.parquet", run).with_columns(country=pl.lit(c)))
    S[name] = pl.concat(parts)
print(f"all streams ready in {time.time()-t0:.0f}s")
""")

md("## 3. Evaluation")
code(r"""
SAMPLE_IDS = sample.select(pl.col("entity_id").alias("s1"))

def fwd_pairs(fwd):
    return pl.concat([S[n].filter(pl.col("rank") <= k).select("s1", "a", "country") for n, k in fwd.items() if k > 0]).unique()

def evaluate(label, fwd, rev=None):
    rev = rev or {}
    F = fwd_pairs(fwd)
    Fs = F.join(SAMPLE_IDS, on="s1", how="semi")
    found = Fs.select("s1", "a")
    if rev:
        found = pl.concat([found] + [RT[n].filter(pl.col("rank") <= k).select("s1", "a") for n, k in rev.items() if k > 0]).unique()
    hit = truth.join(found.with_columns(f=pl.lit(True)), on=["s1", "a"], how="left").with_columns(found=pl.col("f").fill_null(False)).drop("f")
    per = (sample.select(pl.col("entity_id").alias("s1"), "country", "card")
                 .join(hit.group_by("s1").agg(t=pl.col("found").sum()), on="s1", how="left")
                 .join(Fs.group_by("s1").agg(n=pl.len()), on="s1", how="left")
                 .with_columns(pl.col("t").fill_null(0), pl.col("n").fill_null(0))
                 .with_columns(f=pl.when(pl.col("card") == 0).then(1.0)
                                  .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t"))))))
    row = {"variant": label}
    for c in COUNTRIES:
        extra = 0.0
        if rev:
            rp = pl.concat([RR[n].filter((pl.col("rank") <= k) & (pl.col("country") == c)).select("s1", "a") for n, k in rev.items() if k > 0]).unique()
            new = rp.join(F.filter(pl.col("country") == c).select("s1", "a"), on=["s1", "a"], how="anti").height
            extra = new / N_RAND_AUX * N_AUX[c] / N_S1[c]
        pc, hc = per.filter(pl.col("country") == c), hit.filter(pl.col("country") == c)
        row[f"cand_{c}"] = pc["n"].mean() + extra
        row[f"recall_{c}"] = hc["found"].mean() * 100
        row[f"oracle_{c}"] = pc["f"].mean()
    hi = hit.filter(pl.col("country") == "India")
    row["IN_native"] = hi.filter(pl.col("native"))["found"].mean() * 100
    row["IN_latin"] = hi.filter(~pl.col("native"))["found"].mean() * 100
    for m in ["cand", "recall", "oracle"]:
        row[m] = sum(W[c] * row[f"{m}_{c}"] for c in COUNTRIES)
    return row

results = []
def run(label, fwd, rev=None):
    results.append(evaluate(label, fwd, rev))

NR = {"rev_name_norm": 1, "rev_addr_raw": 1}
NRT = {"rev_name_translit": 1, "rev_addr_raw": 1}
SK = {"rev_name_skel_native": 1}

# references
run("B0 raw K10 (teammate K10 recreation)", {"name_raw": 10, "addr_raw": 10})
run("B2-like: raw K20 + reverse top1", {"name_raw": 20, "addr_raw": 20}, NR)
# step-by-step at K10
run("A  norm name + raw addr K10", {"name_norm": 10, "addr_raw": 10})
run("A + reverse1", {"name_norm": 10, "addr_raw": 10}, NR)
run("A(translit) + reverse1(translit)", {"name_translit": 10, "addr_raw": 10}, NRT)
run("A + reverse1 + native-skel k1", {"name_norm": 10, "addr_raw": 10, "name_skel_native": 1}, NR)
run("A + reverse1 + native-skel k1 + rev-skel1", {"name_norm": 10, "addr_raw": 10, "name_skel_native": 1}, {**NR, **SK})
run("A(translit) + rev1(translit) + skel k1 + rev-skel1", {"name_translit": 10, "addr_raw": 10, "name_skel_native": 1}, {**NRT, **SK})
run("A + reverse2", {"name_norm": 10, "addr_raw": 10}, {"rev_name_norm": 2, "rev_addr_raw": 2})
# budget sweep for the full combination
FULL = lambda K, ks=1, r=1: ({"name_norm": K, "addr_raw": K, "name_skel_native": ks}, {"rev_name_norm": r, "rev_addr_raw": r, "rev_name_skel_native": r})
for K in [2, 3, 5, 7, 10, 15, 20]:
    run(f"SWEEP full combo K{K}", *FULL(K))
for K in [3, 5, 7, 10]:
    run(f"SWEEP full combo K{K} rev2", *FULL(K, 1, 2))
# asymmetric: fewer name candidates, more address candidates (address is the stronger signal)
for kn, ka in [(3, 7), (5, 10), (5, 15), (7, 10)]:
    run(f"SWEEP name K{kn} addr K{ka} + rev1 + skel", {"name_norm": kn, "addr_raw": ka, "name_skel_native": 1}, {**NR, **SK})
R = pl.DataFrame(results)
R.write_csv(f"{ART}/results.csv")
R.select("variant", "cand", "recall", "oracle", "cand_US", "oracle_US", "cand_India", "oracle_India", "IN_native", "IN_latin").with_columns(pl.col(pl.Float64).round(4))
""")

md("## 4. Oracle vs candidate budget")
code(r"""
fig, ax = plt.subplots(figsize=(9, 5.5))
for pref, col, lab in [("SWEEP full combo K", "tab:green", "full combo, rev top1"), ("SWEEP name", "tab:orange", "asymmetric name/addr K")]:
    r = R.filter(pl.col("variant").str.starts_with(pref) & ~pl.col("variant").str.ends_with("rev2")).sort("cand")
    ax.plot(r["cand"], r["oracle"], "o-", color=col, label=lab)
r = R.filter(pl.col("variant").str.ends_with("rev2")).sort("cand")
ax.plot(r["cand"], r["oracle"], "s--", color="tab:purple", label="full combo, rev top2")
for lab, mk in [("B0 raw K10 (teammate K10 recreation)", "kx"), ("B2-like: raw K20 + reverse top1", "r^")]:
    r = R.filter(pl.col("variant") == lab); ax.plot(r["cand"], r["oracle"], mk, ms=10, label=lab)
ax.set_xlabel("candidates per S1 (train-weighted, reverse volume estimated)"); ax.set_ylabel("oracle macro F0.5 (train-weighted)")
ax.grid(alpha=0.3); ax.legend(); plt.show()
""")

md("## 5. What is still missed? (full combo K10)")
code(r"""
fwd, rev = FULL(10)
F = fwd_pairs(fwd).join(SAMPLE_IDS, on="s1", how="semi").select("s1", "a")
found = pl.concat([F] + [RT[n].filter(pl.col("rank") <= k).select("s1", "a") for n, k in rev.items()]).unique()
hit = truth.join(found.with_columns(f=pl.lit(True)), on=["s1", "a"], how="left").with_columns(found=pl.col("f").fill_null(False))
miss = hit.filter(~pl.col("found"))
print(f"missed {miss.height:,} of {hit.height:,} true edges ({miss.height/hit.height*100:.2f}%)")
print(miss.group_by("country", "src", "native", "empty_addr").len().with_columns(pct_of_edges=pl.col("len") / hit.height * 100).sort("len", descending=True))
names = (miss.sample(15, seed=1).join(s1.select(pl.col("entity_id").alias("s1"), n1="business_name", a1="business_address"), on="s1")
             .join(aux.select(pl.col("entity_id").alias("a"), n2="business_name", a2="business_address"), on="a"))
names.select("country", "n1", "n2", "a1", "a2")
""")

md(r"""
## 6. Conclusions (holdout, 20k US + 20k India, full-density indexes)

| Config | cand/S1 | oracle | note |
|---|---:|---:|---|
| B0 teammate K10 recreation | 37.9 | 0.9778 | reference |
| **full combo K3 + rev1** | **14.8** | **0.9791** | beats B0 with 2.6x fewer candidates |
| full combo K3 + rev2 | 22.4 | 0.9842 | |
| full combo K5 + rev2 | 28.5 | 0.9866 | |
| **full combo K7 + rev2** | **35.4** | **0.9880** | +0.0102 over B0 with fewer candidates |
| full combo K10 + rev2 | 46.4 | 0.9896 | = B2-like oracle at 58% of its volume |
| B2-like raw K20 + rev1 | 79.5 | 0.9894 | teammate's latest design |
| full combo K20 + rev1 | 80.3 | 0.9906 | beats B2-like at equal volume |

*full combo* = normalized name K + raw address K + native-script skeleton k1, plus reverse (aux → all S1) top-r on normalized name, raw address and
native skeleton.

1. **Reverse search is the strongest component**: A K10 → A K10 + rev1 is +0.0070 for +2.1 cand/S1. Reverse top-2 beats a larger forward K at the
   same volume everywhere on the curve (K5 rev2 0.9866 @ 28.5 vs K7 rev1 0.9857 @ 29.4).
2. Preprocessing (norm name + raw address) is +0.0024 for free; native skeleton (forward + reverse) +0.0006 more; transliterated vs normalized
   names is a tie.
3. Asymmetric name/address K gives no gain over symmetric K.
4. Remaining misses (K10 rev1, 3.7% of edges): native-script names with truncated addresses (esp. Telugu/Devanagari), unrelated alias names
   (`Cirakelo`, `Pyravio`, domains) with partial addresses, and empty aux addresses with generic names.

**Next:** reverse top-3; a cheap learned re-ranker over the union to cut volume; dense multilingual retrieval aimed at the remaining misses.
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (entity)", "language": "python"}
nbf.write(nb, "b002_combined.ipynb")
print("written")
