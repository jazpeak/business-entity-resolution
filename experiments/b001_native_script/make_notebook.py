"""Generates b001_native_script.ipynb (keeps the notebook source reviewable as plain Python)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# B001 — Native-script names in blocking

**Question.** 13–24% of India S2/S3 business names are written in an Indic script (Devanagari, Tamil, Kannada, …) while every
S1 name is Latin. Character n-grams of `Prime Consultants` and `प्राइम कंसल्टेंट्स` share nothing, so the name channel of the
current blocker cannot retrieve these records at all. Does a transliterated / phonetic name view raise the blocking oracle
at (about) the same candidate budget?

**Baseline (teammate's blocker, recreated with exact top-K):** same-country, four streams
`S1 name→S2 names`, `S1 addr→S2 addrs`, `S1 name→S3 names`, `S1 addr→S3 addrs`; char TF-IDF (names 3–5-grams, addresses 3-grams),
top-10 per stream, union. Reported by teammate on their 10k fold-0 cohort: **edge recall 96.39%, oracle F0.5 0.98746, 37.85 candidates/S1.**
Their exact text preprocessing is unknown, so two baselines are run: **B0** (lowercase only) and **B1** (lowercase + Latin accent folding
+ punctuation stripping + `<NULL>` removal — the likely teammate setup). All variants are compared against **B1**.

**Variants** (all at top-10 per stream unless stated)
| ID | Change vs B1 |
|---|---|
| V1 | name stream uses `anyascii` transliteration on both sides |
| V1b | V1 + address stream also transliterated (native-script state names) |
| V2 | name stream uses the phonetic *skeleton* on both sides |
| V3 | B1 + extra small stream: S1 skeleton → skeleton index of **native-script aux names only**, top-k (k = 1, 2, 3, 5) |
| V4 | B1 + full skeleton name stream (6 streams) |
| V5 | V1b + native-only skeleton stream, top-k (k = 1, 2, 3) |
| Control | B1 with top-11 / top-12 per stream (budget-matched to V3/V5) |

**Metrics** (per S1, then averaged): candidates/S1 (mean, p95); edge recall; **oracle F0.5** = F0.5 of a perfect matcher restricted to
the candidates (precision 1, recall = found/true; singletons score 1). Reported per country and train-weighted (60% US / 40% India).
""")

code(r"""
import os, re, time, numpy as np, polars as pl
import matplotlib.pyplot as plt

D = "/path/to/Entity/student_resource/dataset/train"
N_PER_COUNTRY = int(os.environ.get("B001_N", 20_000))   # sampled S1 per country
KMAX = 20                                                # retrieve top-20 once, cut to smaller K later
SEED = 0
ART = f"artifacts_n{N_PER_COUNTRY}"; os.makedirs(ART, exist_ok=True)
W = {"US": 0.6, "India": 0.4}                            # train S1 country mix
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220); pl.Config.set_fmt_str_lengths(70)
""")

md("## 1. Load data")
code(r"""
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
NONLATIN = r"[^\p{Latin}\p{Common}\p{Inherited}\s]"
s1 = rd(f"{D}/train_source1.tsv")
aux = pl.concat([rd(f"{D}/train_source2.tsv").with_columns(src=pl.lit("S2")),
                 rd(f"{D}/train_source3.tsv").with_columns(src=pl.lit("S3"))])
aux = aux.with_columns(native=pl.col("business_name").str.contains(NONLATIN),
                       empty_addr=pl.col("business_address") == "")
gt = rd(f"{D}/train_ground_truth.tsv")
edges = (gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
           .filter(pl.col("matched_entity_ids") != "")
           .rename({"source1_entity_id": "s1", "matched_entity_ids": "a"}))
print(f"S1 {s1.height:,} | aux {aux.height:,} | positive edges {edges.height:,}")
""")

md("## 2. Stratified S1 sample (per country, proportional over true-match cardinality 0…7+)")
code(r"""
card = gt.select(pl.col("source1_entity_id").alias("entity_id"),
                 card=pl.when(pl.col("matched_entity_ids") == "").then(0)
                        .otherwise(pl.col("matched_entity_ids").str.split(",").list.len()))
s1c = s1.join(card, on="entity_id").with_columns(cbin=pl.col("card").clip(0, 7))
quota = s1c.group_by("country", "cbin").len().with_columns(
    q=(pl.col("len") / pl.col("len").sum().over("country") * N_PER_COUNTRY).round().cast(pl.Int64))
sample = (s1c.sample(fraction=1.0, shuffle=True, seed=SEED)
             .with_columns(r=pl.int_range(pl.len()).over("country", "cbin"))
             .join(quota.select("country", "cbin", "q"), on=["country", "cbin"])
             .filter(pl.col("r") < pl.col("q")).drop("r", "q"))
truth = (edges.join(sample.select(pl.col("entity_id").alias("s1"), "country"), on="s1")
              .join(aux.select(pl.col("entity_id").alias("a"), "src", "native", "empty_addr"), on="a"))
print(sample.group_by("country").agg(pl.len(), singleton_pct=(pl.col("card") == 0).mean() * 100, mean_card=pl.col("card").mean()))
print(truth.group_by("country", "src").agg(edges=pl.len(), native_name_pct=pl.col("native").mean() * 100).sort("country", "src"))
""")

md(r"""
## 3. Text views
* `raw` — lowercase only (B0).
* `norm` — lowercase, Latin accents folded, punctuation/symbols → space, `<NULL>` removed (B1). Indic text is left as is.
* `translit` — `anyascii` transliteration of every script to ASCII, then the same cleaning.
* `skel` — phonetic skeleton of the transliteration: digraphs folded (sh→s, th→t, ph→f, …), soft c→s / hard c→k, voiced/unvoiced
  pairs merged (d→t, g→k, b→p — Tamil script does not distinguish them), nasal m→n before a consonant, doubled letters collapsed,
  non-initial vowels dropped. `Prime Consultants Private Limited` and `प्राइम कंसल्टेंट्स प्राइवेट लिमिटेड` both become
  `prm knsltnts prvt lmtt`; `Shiva Media` and `சிவா மீடியா` both become `sv mt`.
""")
code(r"""
from b001_lib import v_norm, v_translit, v_skel   # implementations live in b001_lib.py

for s in ["Prime Consultants Private Limited", "प्राइम कंसल्टेंट्स प्राइवेट लिमिटेड", "Shiva Media Private Limited",
          "சிவா மீடியா பிரைவேட் லிமிடெட்", "Unique Technology Pvt Ltd", "ಯುನೀಕ್ ಟೆಕ್ನಾಲಜಿ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್",
          "Rapid Télecom Systems Inc", "Plot 5, महाराष्ट्र, <NULL>"]:
    print(f"{s[:36]:38} norm={v_norm(s)[:34]!r:38} translit={v_translit(s)[:34]!r:38} skel={v_skel(s)!r}")
""")

md(r"""
## 4. Retrieval streams
Exact cosine top-K on the GPU (`b001_lib.topk_search`: hashed char TF-IDF + cuSPARSE SpMM; verified against sklearn+`sparse_dot_topn` — differences are only ties at the rank-K boundary) (the teammate's production blocker approximates this with selective postings; they measured
exact K10 oracle 0.98746 vs production 0.98777, so exact search is a faithful reference). Every stream is computed once at top-20 per
(country, source) and cached as parquet; variants are unions of streams cut at different K.
""")
code(r"""
STREAMS = {  # name -> (field, view, char n-gram range, restrict aux to native-script names?)
    "name_raw":         ("business_name",    "raw",      (3, 5), False),
    "addr_raw":         ("business_address", "raw",      (3, 3), False),
    "name_norm":        ("business_name",    "norm",     (3, 5), False),
    "addr_norm":        ("business_address", "norm",     (3, 3), False),
    "name_translit":    ("business_name",    "translit", (3, 5), False),
    "addr_translit":    ("business_address", "translit", (3, 3), False),
    "name_skel":        ("business_name",    "skel",     (3, 4), False),
    "name_skel_native": ("business_name",    "skel",     (3, 4), True),
}

from b001_lib import topk_search

t_all = time.time()
for name, (field, view, ngram, native_only) in STREAMS.items():
    for country in sample["country"].unique().sort():
        q = sample.filter(pl.col("country") == country)
        for src in ["S2", "S3"]:
            path = f"{ART}/{name}__{country}__{src}.parquet"
            if os.path.exists(path):
                continue
            d = aux.filter((pl.col("country") == country) & (pl.col("src") == src))
            if native_only:
                d = d.filter(pl.col("native"))
            if d.height == 0:
                continue
            t = time.time()
            r, c, v, k = topk_search(q[field].to_list(), d[field].to_list(), view, ngram, k=KMAX)
            pl.DataFrame({"s1": q["entity_id"].gather(r), "a": d["entity_id"].gather(c), "score": v, "rank": k}).write_parquet(path)
            print(f"  {name:17} {country:6} {src}: {q.height:,} q x {d.height:,} docs  {time.time()-t:6.1f}s")
print(f"retrieval wall time {time.time()-t_all:.0f}s")

S = {}
for name in STREAMS:
    parts = [pl.read_parquet(f"{ART}/{f}").with_columns(country=pl.lit(f.split("__")[1]), src=pl.lit(f.split("__")[2][:2]))
             for f in sorted(os.listdir(ART)) if f.startswith(name + "__")]
    S[name] = pl.concat(parts)
    print(f"{name:17} {S[name].height:>9,} rows")
""")

md("## 5. Evaluation")
code(r"""
def build(spec):
    # spec: {stream_name: K}; union of top-K of each stream
    return pl.concat([S[n].filter(pl.col("rank") <= k).select("s1", "a") for n, k in spec.items() if k > 0]).unique()

def evaluate(label, spec):
    C = build(spec)
    hit = truth.join(C.with_columns(found=pl.lit(True)), on=["s1", "a"], how="left").with_columns(pl.col("found").fill_null(False))
    per = (sample.select(pl.col("entity_id").alias("s1"), "country", "card")
                 .join(hit.group_by("s1").agg(t=pl.col("found").sum()), on="s1", how="left")
                 .join(C.group_by("s1").agg(n=pl.len()), on="s1", how="left")
                 .with_columns(pl.col("t").fill_null(0), pl.col("n").fill_null(0))
                 .with_columns(f=pl.when(pl.col("card") == 0).then(1.0)
                                  .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t"))))))
    row = {"variant": label}
    for c in ["US", "India"]:
        pc, hc = per.filter(pl.col("country") == c), hit.filter(pl.col("country") == c)
        row[f"cand_{c}"] = pc["n"].mean()
        row[f"recall_{c}"] = hc["found"].mean() * 100
        row[f"oracle_{c}"] = pc["f"].mean()
    row["cand_mean"] = sum(W[c] * row[f"cand_{c}"] for c in W)
    row["cand_p95"] = per["n"].quantile(0.95)
    row["recall"] = sum(W[c] * row[f"recall_{c}"] for c in W)
    row["oracle"] = sum(W[c] * row[f"oracle_{c}"] for c in W)
    hi = hit.filter(pl.col("country") == "India")
    row["recall_IN_native_edges"] = hi.filter(pl.col("native"))["found"].mean() * 100
    row["recall_IN_latin_edges"] = hi.filter(~pl.col("native"))["found"].mean() * 100
    return row, hit, per

B1 = {"name_norm": 10, "addr_norm": 10}
TR = {"name_translit": 10, "addr_translit": 10}
results, HITS = [], {}
def run(label, spec):
    row, hit, per = evaluate(label, spec); results.append(row); HITS[label] = (hit, per); return row

run("B0 raw K10", {"name_raw": 10, "addr_raw": 10})
for k in [1, 3, 5, 10, 15, 20]:
    run(f"B1 norm K{k}", {"name_norm": k, "addr_norm": k})
for k in [11, 12]:
    run(f"Control B1 K{k}", {"name_norm": k, "addr_norm": k})
run("V1 translit name K10", {"name_translit": 10, "addr_norm": 10})
run("V1b translit name+addr K10", TR)
run("V2 skeleton name K10", {"name_skel": 10, "addr_norm": 10})
for k in [1, 2, 3, 5]:
    run(f"V3 B1 + native-skel k{k}", {**B1, "name_skel_native": k})
run("V4 B1 + skel name K10", {**B1, "name_skel": 10})
for k in [1, 2, 3]:
    run(f"V5 V1b + native-skel k{k}", {**TR, "name_skel_native": k})

R = pl.DataFrame(results)
R.write_csv(f"{ART}/results.csv")
show = ["variant", "cand_mean", "cand_p95", "recall", "oracle", "oracle_US", "oracle_India", "recall_IN_native_edges", "recall_IN_latin_edges"]
R.select(show).with_columns(pl.col(pl.Float64).round(5))
""")

md("### Baseline sanity check vs. teammate's reported numbers (their 10k fold-0 cohort, ~60/40 US/India)")
code(r"""
for lab in ["B0 raw K10", "B1 norm K10"]:
    b = R.filter(pl.col("variant") == lab).row(0, named=True)
    print(f"ours {lab:12}: recall {b['recall']:.2f}%  oracle {b['oracle']:.5f}  cand/S1 {b['cand_mean']:.2f}")
print(f"teammate         : recall 96.39%  oracle 0.98746  cand/S1 37.85")
""")

md("## 6. Candidate budget vs oracle")
code(r"""
fig, ax = plt.subplots(figsize=(8, 5))
base = R.filter(pl.col("variant").str.starts_with("B1") | pl.col("variant").str.starts_with("Control")).sort("cand_mean")
ax.plot(base["cand_mean"], base["oracle"], "o-", color="grey", label="B1 baseline (K per stream)")
b0 = R.filter(pl.col("variant") == "B0 raw K10")
ax.plot(b0["cand_mean"], b0["oracle"], "x", color="black", ms=10, label="B0 raw K10")
for pref, col in [("V1 ", "tab:blue"), ("V1b", "tab:cyan"), ("V2", "tab:orange"), ("V3", "tab:green"), ("V4", "tab:red"), ("V5", "tab:purple")]:
    r = R.filter(pl.col("variant").str.starts_with(pref)).sort("cand_mean")
    ax.plot(r["cand_mean"], r["oracle"], "o-", color=col, label=pref)
ax.set_xlabel("mean candidates per S1 (train-weighted)"); ax.set_ylabel("oracle macro F0.5 (train-weighted)")
ax.set_xlim(15, 80); ax.set_ylim(0.975, 0.995); ax.grid(alpha=0.3); ax.legend()
plt.show()
""")

md("## 7. Where are the remaining misses? (best variant vs baseline)")
code(r"""
best = R.filter(pl.col("variant").str.starts_with("V") & (pl.col("cand_mean") < 42)).sort("oracle", descending=True).row(0, named=True)["variant"]
print("best variant within ~baseline budget:", best)
for lab in ["B1 norm K10", best]:
    hit = HITS[lab][0]
    print(f"\n{lab}: missed edges by slice")
    print(hit.filter(~pl.col("found")).group_by("country", "src", "native", "empty_addr").len()
             .with_columns(pct_of_all_edges=pl.col("len") / hit.height * 100).sort("len", descending=True))
""")
code(r"""
# examples of edges recovered by the best variant and of edges still missed
h0, h1 = HITS["B1 norm K10"][0], HITS[best][0]
cmp = h0.select("s1", "a", f0="found").join(h1.select("s1", "a", f1="found"), on=["s1", "a"])
names = lambda df: (df.join(s1.select(pl.col("entity_id").alias("s1"), n1="business_name", a1="business_address"), on="s1")
                      .join(aux.select(pl.col("entity_id").alias("a"), n2="business_name", a2="business_address"), on="a"))
print("recovered:", cmp.filter(~pl.col("f0") & pl.col("f1")).height, "| lost:", cmp.filter(pl.col("f0") & ~pl.col("f1")).height)
print(names(cmp.filter(~pl.col("f0") & pl.col("f1")).sample(8, seed=1)).select("n1", "n2", "a1", "a2"))
print(names(cmp.filter(~pl.col("f1")).sample(12, seed=1)).select("n1", "n2", "a1", "a2"))
""")

md(r"""
## 8. Extra combinations (from `combos.py`, same sample and metric, cached streams)
""")
code(r"""
pl.read_csv(f"{ART}/combos.csv").select("variant", "cand", "oracle", "recall", "cand_US", "oracle_US", "cand_India", "oracle_India", "IN_native", "IN_latin")
""")

md(r"""
## 9. Conclusions (20k US + 20k India S1, full train S2/S3 indexes)

1. **Baseline does not reproduce the teammate's numbers.** Ours: 94.0% edge recall / oracle 0.9775 at 37.9 cand/S1 (B0);
   teammate: 96.39% / 0.98746 at 37.85. Their exact preprocessing/vectorizer settings are needed to close this.
2. **Biggest free win is preprocessing, not transliteration:** normalize *names* (accent fold, punctuation) but keep *addresses* raw
   (lowercase only). Stripping punctuation from India addresses (`1-D-206`, `No.337/P3`) destroys discriminative n-grams.
   Oracle 0.9775 → **0.9798** at the same 37.8 cand/S1 (India 0.9685 → 0.9708, US 0.9836 → 0.9858).
3. **Native-script fix helps, but modestly.** On top of (2), a native-only skeleton stream adds:
   k1: +0.0005 oracle for +0.8 cand/S1 (India +0.0013 for +2.0); k3: +0.0010 for +2.4 (India +0.0024 for +5.9);
   native-script edge recall 82.7% → 85.6%. That is about twice as budget-efficient as raising K for every stream (B0 K10→K11:
   +0.0013 for +4.0), but the absolute gain is small because the address stream already finds most native-script matches.
4. Replacing the name stream with the skeleton (V2) hurts: the skeleton is too coarse for Latin names.
   Full transliteration of addresses (V1b) is worse than raw addresses (loses punctuation).
5. **Remaining native-script misses (~14%)** are mostly generic names (`Star Global Private Limited`) with weak/truncated addresses —
   neither name-only nor address-only top-k surfaces them. They need joint name+address scoring rather than a better name view.
6. Largest remaining miss slices (B1): India S3 Latin (1.6% of edges), India native (1.9%), US non-empty (1.4%), empty aux address (1.2%).

**Recommended blocker so far:** `norm/translit name K10 + raw addr K10 + native-skel k1–3`; oracle 0.9803–0.9808 at 38.6–40.1 cand/S1.
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (entity)", "language": "python"}
nbf.write(nb, "b001_native_script.ipynb")
print("written")
