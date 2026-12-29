"""Audit of the M005/M006 house-number parser (parse_addr in m005_feature_suite/feature_suite.py, copied verbatim below).

On true (S1, aux) pairs the house number should almost always agree (noise aside); on hard non-matches from the same
shortlist it should often differ. Every disagreement on true pairs is sorted into a cause, with examples. CPU only, dev S1 sample.
"""
import re, sys
import polars as pl
from anyascii import anyascii
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(70)

# ---- verbatim from feature_suite.py
_HN = re.compile(r"(?<![\w])(\d+[a-z]?(?:[-/]\w+)*)", re.I)
_DIG = re.compile(r"\d+")
def hn_of(a):
    low = (a or "").replace("<NULL>", " ").lower()
    m = _HN.search(low); hn_full = m.group(1) if m else ""
    return (_DIG.search(hn_full).group() if hn_full else ""), hn_full, sorted(set(_DIG.findall(low)))

s1, aux, edges, split = load()
S = pl.read_parquet("/path/to/Entity/experiments/m001_pipeline/artifacts/scored_pairs.parquet").filter(pl.col("part") == "dev")
S = S.with_columns(r=pl.col("p").rank("ordinal", descending=True).over("s1"))
pos = S.filter(pl.col("label") == 1).sample(150_000, seed=5)
neg = S.filter((pl.col("label") == 0) & (pl.col("r") <= 5) & (pl.col("p") >= 0.1)).sample(150_000, seed=5)   # hard non-matches the model sees
V1 = s1.select(s1="entity_id", country="country", a1="business_address")
V2 = aux.select(a="entity_id", src="src", a2="business_address", empty="empty_addr")
X = pl.concat([pos, neg]).join(V1, on="s1").join(V2, on="a").filter(~pl.col("empty"))

rows = []
for lab, c, src, a1, a2 in X.select("label", "country", "src", "a1", "a2").iter_rows():
    h1, f1, n1 = hn_of(a1); h2, f2, n2 = hn_of(a2)
    z1, z2 = h1.lstrip("0") or ("0" if h1 else ""), h2.lstrip("0") or ("0" if h2 else "")
    N1, N2 = {x.lstrip("0") or "0" for x in n1}, {x.lstrip("0") or "0" for x in n2}
    if not h1 or not h2: cause = "missing on a side"
    elif h1 == h2: cause = "equal"
    elif z1 == z2: cause = "BUG zero padding (0017 vs 17)"
    elif z1 in N2 and z2 in N1: cause = "BUG wrong number picked (both numbers present on both sides, order differs)"
    elif z1 in N2 or z2 in N1: cause = "BUG? picked number exists on the other side but other side picked another"
    elif z1.startswith(z2) or z2.startswith(z1) or z1.endswith(z2) or z2.endswith(z1): cause = "truncated / extra digits"
    elif z1.isdigit() and z2.isdigit() and abs(int(z1[:12]) - int(z2[:12])) <= 10: cause = "off by <=10"
    else: cause = "different number"
    rows.append((lab, c, src, cause, h1, h2, a1, a2, len(h1)))
R = pl.DataFrame(rows, schema=["label", "country", "src", "cause", "hn1", "hn2", "a1", "a2", "len1"], orient="row")

print("=== outcome of the current parser: true pairs (label 1) vs hard non-matches (label 0), by country")
t = R.group_by("country", "label", "cause").len().with_columns(pct=(pl.col("len") / pl.col("len").sum().over("country", "label") * 100).round(2))
print(t.sort("country", "label", "len", descending=[False, True, True]))
print("\n=== what the parser picks as the house number (true pairs): length of the picked number")
print(R.filter(pl.col("label") == 1).group_by("country", "len1").len().sort("country", "len1"))
for cause in [c for c in R["cause"].unique().to_list() if c != "equal"]:
    for ctry in ["US", "India"]:
        ex = R.filter((pl.col("label") == 1) & (pl.col("cause") == cause) & (pl.col("country") == ctry))
        if ex.height == 0: continue
        print(f"\n--- TRUE pairs, {ctry}: {cause}  ({ex.height:,})")
        for r in ex.sample(min(6, ex.height), seed=2).iter_rows(named=True):
            print(f"   hn {r['hn1']!r:10} vs {r['hn2']!r:10} | S1: {anyascii(r['a1'])[:70]}  ||  aux: {anyascii(r['a2'])[:70]}")
R.write_parquet("artifacts/hn_audit.parquet")
