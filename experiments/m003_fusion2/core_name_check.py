"""Diagnostic: can a 'core-name containment' key resolve empty-address records?

1. From DEV true pairs, learn which tokens the noise generator ADDS to aux names (filler) and which are legal forms.
2. core(name) = normalized tokens minus filler/legal tokens.
3. For each holdoutB empty-address true edge: candidates = S1 of the same country whose core tokens CONTAIN all core tokens
   of the aux (inverted index intersection, scalable). Count them. Exactly one candidate that is the owner = resolvable.
Compared against what M002/M003 currently find. Diagnostic only (no tuning on holdoutB).
"""
import hashlib, sys
from collections import Counter, defaultdict
import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
from b001_lib import v_translit  # noqa: E402

pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(200); pl.Config.set_fmt_str_lengths(50)
s1, aux, edges, split = load()
tok = lambda s: [t for t in v_translit(s).split() if t]
LEGAL = {"llc", "l", "c", "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "pvt", "private", "lp", "llp",
         "pllc", "pc", "plc", "sa", "sas", "sasu", "sarl", "eurl", "sci", "snc", "ei", "the", "and", "of", "m", "s", "ms", "mr", "mrs", "smt", "sri", "shri"}

# ---- 1. learn filler tokens from DEV true pairs: added in aux relative to S1
dev = split.filter(pl.col("split") == "dev").select(pl.col("source1_entity_id").alias("s1"))
pairs = (edges.join(dev, on="s1").sample(400_000, seed=0)
              .join(s1.select(pl.col("entity_id").alias("s1"), n1="business_name"), on="s1")
              .join(aux.select(pl.col("entity_id").alias("a"), n2="business_name"), on="a"))
added, seen = Counter(), Counter()
for n1, n2 in zip(pairs["n1"].to_list(), pairs["n2"].to_list()):
    t1, t2 = set(tok(n1)), set(tok(n2))
    for t in t2:
        seen[t] += 1
        if t not in t1: added[t] += 1
s1_tok = Counter(t for n in s1["business_name"].to_list()[:400_000] for t in set(tok(n)))
filler = {t for t, c in added.items() if c >= 200 and c / seen[t] > 0.5}
print(f"learned {len(filler)} filler tokens (added by the noise >50% of the times they appear), top 40 by count:")
print(sorted(filler, key=lambda t: -added[t])[:40])
DROP = LEGAL | filler
core = lambda s: frozenset(t for t in tok(s) if t not in DROP and len(t) > 1)

# ---- 2. inverted index over S1 core tokens, per country
S1c = s1.select("entity_id", "country", "business_name").to_dicts()
index = defaultdict(lambda: defaultdict(set)); cores = {}
for r in S1c:
    c = core(r["business_name"]); cores[r["entity_id"]] = c
    for t in c: index[r["country"]][t].add(r["entity_id"])
def containing(country, ctoks):
    if not ctoks: return set()
    sets = sorted((index[country].get(t, set()) for t in ctoks), key=len)
    out = set(sets[0])
    for s in sets[1:]:
        out &= s
        if not out: break
    return out

# ---- 3. holdoutB empty-address true edges (from the M002 analysis) + current outcome
T = pl.read_parquet("/path/to/Entity/experiments/m002_mdeberta/artifacts/analysis/empty_addr_true_edges.parquet")
rows = []
for e in T.select("s1", "a", "n2", "country", "found", "uniq").to_dicts():
    ct = core(e["n2"]); cand = containing(e["country"], ct)
    rows.append({**e, "core_tokens": len(ct), "n_containing": len(cand), "owner_in": e["s1"] in cand})
R = pl.DataFrame(rows).with_columns(
    key=pl.when(pl.col("core_tokens") == 0).then(pl.lit("no core tokens left"))
         .when(~pl.col("owner_in")).then(pl.lit("owner does NOT contain aux core (name changed)"))
         .when(pl.col("n_containing") == 1).then(pl.lit("UNIQUE: only the owner contains it"))
         .when(pl.col("n_containing") <= 3).then(pl.lit("2-3 S1 contain it")).otherwise(pl.lit(">3 S1 contain it")))
print(f"\nholdoutB empty-address true edges: {R.height:,}; currently found (M002): {R['found'].sum():,}")
print(R.group_by("key").agg(n=pl.len(), currently_found=pl.col("found").sum(), currently_missed=(~pl.col("found")).sum())
       .with_columns(pct=pl.col("n") / R.height * 100).sort("n", descending=True))
print("\ncross-tab with the exact-name uniqueness used before:")
print(R.group_by("uniq", "key").agg(n=pl.len(), missed=(~pl.col("found")).sum()).sort("uniq", "n", descending=[False, True]))
u = R.filter(pl.col("key").str.starts_with("UNIQUE") & ~pl.col("found"))
print(f"\n=> missed today but core-key UNIQUE (resolvable by rule/feature): {u.height:,} edges")
print(u.sample(10, seed=1).select("n2", "country").join(T.select("n2", "n1").unique("n2"), on="n2"))
# precision check of the rule on the OTHER side: how often is a 'unique containing S1' the wrong one? (unmatched aux -> false links)
Aall = aux.filter(pl.col("empty_addr")).select("entity_id", "country", "business_name")
owner = dict(zip(edges["a"].to_list(), edges["s1"].to_list()))
samp = Aall.sample(60_000, seed=2).to_dicts(); ok = wrong_owner = no_owner = 0
for r in samp:
    cand = containing(r["country"], core(r["business_name"]))
    if len(cand) == 1:
        s = next(iter(cand)); o = owner.get(r["entity_id"])
        if o == s: ok += 1
        elif o is None: no_owner += 1
        else: wrong_owner += 1
tot = ok + wrong_owner + no_owner
print(f"\nrule 'exactly one S1 contains the core' on {len(samp):,} random empty-address train records: fires {tot:,} times, "
      f"correct {ok/tot:.1%}, wrong owner {wrong_owner/tot:.1%}, record has no owner {no_owner/tot:.1%}")
