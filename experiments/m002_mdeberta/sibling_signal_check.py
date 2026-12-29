"""Does the entity's OTHER records ("siblings") disambiguate an empty-address record between same-name S1 twins?

Data: DEV split only (holdout stays untouched). Case = empty-address aux record e, its true owner O, and every twin C:
another S1 in the same country with the identical normalized name. Compare e with O's other true records vs C's true records.
Oracle siblings (true labels) -> this is an UPPER BOUND on what a sibling/cluster signal could give.
If siblings carry no information, O and C should win equally often (coin flip).
"""
import re, sys
import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
from b001_lib import v_norm  # noqa: E402

pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220); pl.Config.set_fmt_str_lengths(60)
s1, aux, edges, split = load()
dev = split.filter(pl.col("split") == "dev").select(pl.col("source1_entity_id").alias("s1"))
s1n = s1.select(pl.col("entity_id").alias("s1"), "country", "business_name").with_columns(
    nn=pl.col("business_name").map_elements(v_norm, return_dtype=pl.Utf8))
A = aux.select(pl.col("entity_id").alias("a"), "src", "empty_addr", name="business_name", addr="business_address")
E = edges.join(A, on="a").join(s1n.select("s1", "country", "nn"), on="s1")

# twins: S1 groups (country, normalized name) with >= 2 members
grp = s1n.group_by("country", "nn").agg(members=pl.col("s1"), n=pl.len()).filter(pl.col("n") >= 2)
cases = (E.filter(pl.col("empty_addr")).join(dev, on="s1", how="semi")
          .join(grp, on=["country", "nn"])
          .explode("members").rename({"members": "c"}).filter(pl.col("c") != pl.col("s1"))
          .select(e="a", O="s1", C="c", e_name="name", e_src="src", country="country"))
print(f"dev empty-address true edges: {E.filter(pl.col('empty_addr')).join(dev, on='s1', how='semi').height:,}; "
      f"of which owner has a same-name twin: {cases['e'].n_unique():,} records, {cases.height:,} (record, twin) comparisons")

# noise signature of a name string
JUNK = re.compile(r"^[^\w(]+"); DOM = re.compile(r"^\S+\.(com|in|net|org|co|biz|info|fr)$", re.I)
def sig(n):
    letters = [ch for ch in n if ch.isalpha()]
    case = "upper" if letters and all(ch.isupper() for ch in letters) else ("lower" if letters and all(ch.islower() for ch in letters) else "mixed")
    return f"{case}|{bool(JUNK.match(n))}|{bool(DOM.match(n))}|{'(' in n}"

# records of each S1 excluding the empty record itself
recs = E.select(pl.col("s1").alias("x"), sib="a", sib_name="name", sib_src="src", sib_empty="empty_addr")
def side(col):
    d = cases.join(recs, left_on=col, right_on="x").filter(pl.col("sib") != pl.col("e"))
    n1, n2 = d["e_name"].to_list(), d["sib_name"].to_list()
    d = d.with_columns(r=pl.Series(cpdist(n1, n2, scorer=fuzz.ratio, workers=-1)),
                       ex=pl.Series([a == b for a, b in zip(n1, n2)]),
                       exl=pl.Series([a.lower() == b.lower() for a, b in zip(n1, n2)]),
                       sg=pl.Series([sig(a) == sig(b) for a, b in zip(n1, n2)]),
                       ss=(pl.col("e_src") == pl.col("sib_src")))
    return d.group_by("e", "O", "C").agg(
        best_ratio=pl.col("r").max(), mean_ratio=pl.col("r").mean(), exact=pl.col("ex").any(), exact_ci=pl.col("exl").any(),
        same_sig=pl.col("sg").mean(), n_recs=pl.len(), n_same_src=pl.col("ss").sum(), n_empty=pl.col("sib_empty").sum())
O_ = side("O"); C_ = side("C")
M = cases.join(O_, on=["e", "O", "C"], how="left").join(C_, on=["e", "O", "C"], how="left", suffix="_C").fill_null(0)

def contest(a, b, label):
    win, tie, loss = (M[a] > M[b]).sum(), (M[a] == M[b]).sum(), (M[a] < M[b]).sum()
    dec = win + loss
    print(f"{label:48} owner wins {win:6,} | ties {tie:6,} | twin wins {loss:6,} | owner win rate among decided {win/max(1,dec):.1%}")
print("\n=== owner O (true) vs twin C, comparing e with each side's records (coin flip = 50%) ===")
contest("best_ratio", "best_ratio_C", "best fuzzy name similarity to a record")
contest("mean_ratio", "mean_ratio_C", "mean fuzzy name similarity")
M = M.with_columns(exact_i=pl.col("exact").cast(pl.Int8), exact_C_i=pl.col("exact_C").cast(pl.Int8),
                   exci=pl.col("exact_ci").cast(pl.Int8), exci_C=pl.col("exact_ci_C").cast(pl.Int8))
contest("exact_i", "exact_C_i", "an identical name string among its records")
contest("exci", "exci_C", "identical ignoring case")
contest("same_sig", "same_sig_C", "share of records with same noise style")
contest("n_recs", "n_recs_C", "more records (cardinality)")
contest("n_same_src", "n_same_src_C", "more records from the same source as e")
contest("n_empty", "n_empty_C", "more OTHER empty-address records")

# would a rule based on the best signal actually resolve cases? (per record, all twins at once)
R = M.group_by("e").agg(owner_best=pl.col("best_ratio").first(), twin_best=pl.col("best_ratio_C").max(), n_twins=pl.len())
R = R.with_columns(margin=pl.col("owner_best") - pl.col("twin_best"))
print("\n=== per empty record: owner's best sibling similarity minus the best twin's (all twins) ===")
print(R.select(pl.len().alias("records"), (pl.col("margin") > 0).mean().alias("owner_strictly_best"),
               (pl.col("margin") == 0).mean().alias("tie"), (pl.col("margin") < 0).mean().alias("twin_best")))
for thr in [0, 5, 10, 20]:
    picked = R.filter(pl.col("margin").abs() > thr)
    print(f"  decide only when |margin| > {thr:>2}: covers {picked.height/R.height:5.1%} of records, correct {(picked['margin']>0).mean():.1%}")
print("\nexamples (owner side vs twin side best sibling name):")
ex = M.sample(8, seed=3).join(E.select(pl.col("s1").alias("O"), pl.col("name").alias("owner_sib")).group_by("O").agg(pl.col("owner_sib").head(3)), on="O")
print(ex.select("e_name", "best_ratio", "best_ratio_C", "owner_sib"))
