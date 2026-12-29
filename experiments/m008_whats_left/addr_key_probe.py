"""Probe: address-key blocking channel (house number without zero padding + one of the first 3 street words) for alias-name misses.
Measures on holdoutB: recall of true edges with an address, recall of M006 blocker-missed (FN1) edges, candidates per aux. CPU only."""
import re, sys
import polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
STOP = {"street", "st", "road", "rd", "avenue", "ave", "drive", "dr", "lane", "ln", "court", "ct", "circle", "cir", "boulevard", "blvd", "place", "pl",
        "way", "highway", "hwy", "parkway", "pkwy", "terrace", "trail", "floor", "flat", "shop", "plot", "house", "block", "sector", "no", "nd", "rd",
        "th", "st", "the", "near", "opp", "unit", "apt", "suite", "ste", "room", "fl", "ground", "first", "second", "third", "main", "cross"}
def keys(a):
    a = (a or "").lower()
    m = re.search(r"\d+", a)
    if not m: return []
    hn = m.group().lstrip("0") or "0"
    toks = [t for t in re.findall(r"[^\W\d_]{3,}", a) if t not in STOP][:3]
    return [f"{hn}|{t[:5]}" for t in toks]
s1, aux, edges, split = load()
K1 = s1.select(s1="entity_id", country="country", k=pl.col("business_address").map_elements(keys, return_dtype=pl.List(pl.Utf8))).explode("k").drop_nulls()
K2 = aux.filter(~pl.col("empty_addr")).select(a="entity_id", country="country", k=pl.col("business_address").map_elements(keys, return_dtype=pl.List(pl.Utf8))).explode("k").drop_nulls()
bs = K1.group_by("country", "k").len()
for cap in [20, 50]:
    K1c = K1.join(bs.filter(pl.col("len") <= cap), on=["country", "k"], how="semi")
    C = K2.join(K1c, on=["country", "k"]).select("s1", "a").unique()
    per_aux = C.group_by("a").len()
    import hashlib
    hb = split.filter(pl.col("split") == "holdout").select(s1="source1_entity_id").filter(pl.col("s1").map_elements(lambda x: int(hashlib.sha1(x.encode()).hexdigest()[8:16], 16) % 2 == 1, return_dtype=pl.Boolean))
    TE = edges.join(hb, on="s1").join(aux.filter(~pl.col("empty_addr")).select(a="entity_id"), on="a", how="semi")
    FN = pl.read_parquet("/path/to/Entity/experiments/m006_combined/artifacts/fn_holdoutB_m006.parquet").filter(~pl.col("empty_addr"))
    cov = lambda df: df.join(C, on=["s1", "a"], how="semi").height
    FN1 = FN.filter(pl.col("stage").str.starts_with("FN1"))
    print(f"cap {cap}: pairs {C.height:,} ({C.height/aux.height:.2f}/aux, p99 per aux {per_aux['len'].quantile(.99)}) | holdoutB true edges with address covered "
          f"{cov(TE)/TE.height:.3f} | M006 FN (addr) covered {cov(FN):,}/{FN.height:,} | FN1 blocker misses covered {cov(FN1):,}/{FN1.height:,}")
