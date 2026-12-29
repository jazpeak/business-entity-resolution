"""Quantify the noise patterns seen while sampling train groups (full data, not samples)."""
import polars as pl
from anyascii import anyascii
from unidecode import unidecode

D = "/path/to/Entity/student_resource/dataset"
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(200); pl.Config.set_fmt_str_lengths(60)


def rd(p):
    return pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False, missing_utf8_is_empty_string=True)


SCRIPTS = ["Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam"]


def script_expr(col):
    e = pl.when(pl.col(col).str.contains(r"^[\p{Latin}\p{Common}\p{Inherited}\s]*$")).then(pl.lit("Latin/none"))
    for s in SCRIPTS:
        e = e.when(pl.col(col).str.contains(rf"\p{{{s}}}")).then(pl.lit(s))
    return e.otherwise(pl.lit("Other"))


s1 = rd(f"{D}/train/train_source1.tsv")
s2 = rd(f"{D}/train/train_source2.tsv").with_columns(src=pl.lit("S2"))
s3 = rd(f"{D}/train/train_source3.tsv").with_columns(src=pl.lit("S3"))
aux = pl.concat([s2, s3])
gt = rd(f"{D}/train/train_ground_truth.tsv")
edges = (gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
         .filter(pl.col("matched_entity_ids") != "").rename({"source1_entity_id": "s1", "matched_entity_ids": "a"}))
E = (edges.join(s1.rename({"entity_id": "s1", "business_name": "n1", "business_address": "a1", "country": "c"}), on="s1")
     .join(aux.rename({"entity_id": "a", "business_name": "n2", "business_address": "a2"}).drop("country"), on="a"))
matched_aux = set(E["a"].to_list())
print("positive edges:", E.height)

print("\n=== 1. Script of business_name by source/country (share of records) ===")
for name, df in [("S1", s1.with_columns(src=pl.lit("S1"))), ("S2", s2), ("S3", s3)]:
    t = (df.with_columns(script=script_expr("business_name")).group_by("country", "script").len()
         .with_columns(pct=(pl.col("len") / pl.col("len").sum().over("country") * 100).round(2)).sort("country", "len", descending=[False, True]))
    print(name); print(t)

print("\n=== 1b. Script of business_address (any non-Latin char) by source/country ===")
for name, df in [("S1", s1), ("S2", s2), ("S3", s3)]:
    t = (df.with_columns(nl=pl.col("business_address").str.contains(r"[^\p{Latin}\p{Common}\p{Inherited}\s]"))
         .group_by("country").agg(pct_nonlatin=(pl.col("nl").mean() * 100).round(2)))
    print(name, t.to_dicts())

print("\n=== 2. Positive edges: aux-name script, and S1 entities whose matches are ALL non-Latin names ===")
E = E.with_columns(script=script_expr("n2"))
print(E.group_by("c", "src", "script").len().with_columns(pct=(pl.col("len") / pl.col("len").sum().over("c", "src") * 100).round(2)).sort("c", "src", "len", descending=[False, False, True]))
allnl = E.group_by("s1").agg(all_nl=(pl.col("script") != "Latin/none").all(), c=pl.col("c").first())
print(allnl.group_by("c").agg(pct_s1_all_matches_nonlatin=(pl.col("all_nl").mean() * 100).round(2)))

print("\n=== 3. Name char-3gram Jaccard (positives) raw-lower vs transliterated, by aux script; plus random same-country negatives ===")


def grams(s, n=3):
    s = " " + " ".join(s.lower().split()) + " "
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jac(a, b):
    A, B = grams(a), grams(b)
    return len(A & B) / len(A | B) if A | B else 0.0


samp = E.filter(pl.col("script") != "Latin/none").sample(20000, seed=0).vstack(E.filter(pl.col("script") == "Latin/none").sample(20000, seed=0))
rows = []
for n1, n2, sc, c in samp.select("n1", "n2", "script", "c").iter_rows():
    rows.append((c, sc, jac(n1, n2), jac(n1, unidecode(n2)), jac(n1, anyascii(n2))))
R = pl.DataFrame(rows, schema=["c", "script", "raw", "unidecode", "anyascii"], orient="row")
print(R.group_by("c", "script").agg(pl.len(), *(pl.col(x).median().round(3).alias(f"med_{x}") for x in ["raw", "unidecode", "anyascii"])).sort("c", "len", descending=[False, True]))
# negatives: S1 name vs random non-matching aux name of same country and same script
neg = samp.select("n1", "c", "script").with_columns(n2=samp["n2"].shuffle(seed=1), sc2=samp["script"].shuffle(seed=1))
negrows = [(sc, jac(n1, anyascii(n2))) for n1, n2, sc, sc2 in neg.select("n1", "n2", "script", "sc2").iter_rows() if sc2 != "Latin/none"]
print("random negatives (non-Latin aux, anyascii) median jaccard:", round(pl.Series([x[1] for x in negrows]).median(), 3))
print("examples of transliteration:")
for n1, n2 in samp.filter(pl.col("script") != "Latin/none").head(8).select("n1", "n2").iter_rows():
    print(f"   {n1!r:45} | {n2!r:40} -> unidecode {unidecode(n2)!r:40} | anyascii {anyascii(n2)!r}")

print("\n=== 4. Name corruption patterns in aux records (share of records) ===")
pats = {
    "domain (xxx.com/.in/...)": r"^\S+\.(com|in|net|org|co|biz|info|fr|co\.in)$",
    "leading junk (<<, --, ##, >>)": r"^[^\p{L}\p{N}(]+",
    "DBA / d.b.a / d/b/a / t/a": r"(?i)\b(d\.?b\.?a\.?|d/b/a|t/a|trading as)\b",
    "parenthesized token": r"\(",
    "all uppercase name": r"^[^\p{Ll}]*\p{Lu}[^\p{Ll}]*$",
    "all lowercase name": r"^[^\p{Lu}]*\p{Ll}[^\p{Lu}]*$",
    "non-ASCII Latin (accents)": r"[À-ɏ]",
}
for label, rx in pats.items():
    r = [label]
    for df, nm in [(s1, "S1"), (s2, "S2"), (s3, "S3")]:
        r.append(f"{nm} {df['business_name'].str.contains(rx).mean() * 100:5.2f}%")
    print("  ", " | ".join(r))
dup = lambda col: pl.col(col).str.to_lowercase().str.extract_all(r"\p{L}+").list.eval(pl.element().is_duplicated().any()).list.first()
for df, nm in [(s1, "S1"), (s2, "S2"), (s3, "S3")]:
    print(f"   repeated word in name {nm}: {df.select(dup('business_name').mean())[0,0]*100:.2f}%")

print("\n=== 5. Address patterns ===")
for df, nm in [(s1, "S1"), (s2, "S2"), (s3, "S3")]:
    a = df["business_address"]
    has_letters = a.str.contains(r"\p{L}")
    upper = (a.str.to_uppercase() == a) & has_letters
    parts = a.str.split(", ")
    swap = (parts.list.first().str.contains(r"\d").not_() & parts.list.last().str.contains(r"\d")).mean() * 100
    print(f"   {nm}: uppercase {upper.mean()*100:5.1f}% | empty {(a == '').mean()*100:4.2f}% | reordered (number in last part, not first) {swap:4.1f}%")
# empty address among matched vs unmatched aux
aux_m = aux.with_columns(matched=pl.col("entity_id").is_in(list(matched_aux)))
print(aux_m.group_by("src", "matched").agg(pct_empty_addr=((pl.col("business_address") == "").mean() * 100).round(2)).sort("src", "matched"))

print("\n=== 6. House/street number agreement on positive edges (first number in each address) ===")
num = lambda c: pl.col(c).str.extract(r"(\d+)", 1)
N = E.with_columns(x1=num("a1"), x2=num("a2"))
N = N.with_columns(cat=pl.when(pl.col("x1").is_null()).then(pl.lit("S1 has no number"))
                   .when(pl.col("x2").is_null()).then(pl.lit("aux has no number"))
                   .when(pl.col("x1") == pl.col("x2")).then(pl.lit("equal"))
                   .when(pl.col("x1").str.starts_with(pl.col("x2")) | pl.col("x2").str.starts_with(pl.col("x1"))).then(pl.lit("prefix (truncated/extended)"))
                   .when(pl.col("x1").str.len_chars() == pl.col("x2").str.len_chars()).then(pl.lit("same length, differs"))
                   .otherwise(pl.lit("other mismatch")))
print(N.group_by("c", "src", "cat").len().with_columns(pct=(pl.col("len") / pl.col("len").sum().over("c", "src") * 100).round(2)).sort("c", "src", "len", descending=[False, False, True]))
print("  examples of 'same length, differs':")
for a1, a2 in N.filter(pl.col("cat") == "same length, differs").sample(5, seed=2).select("a1", "a2").iter_rows():
    print(f"     {a1!r} | {a2!r}")

print("\n=== 7. Singletons vs matched S1: do they look different? ===")
s1f = s1.join(gt.select(pl.col("source1_entity_id").alias("entity_id"), single=pl.col("matched_entity_ids") == ""), on="entity_id")
normname = pl.col("business_name").str.to_lowercase().str.replace_all(r"[^\p{L}\p{N} ]", "").str.replace_all(r"\s+", " ")
s1f = s1f.with_columns(nn=normname).with_columns(name_freq=pl.len().over("nn"))
print(s1f.group_by("country", "single").agg(pl.len(), name_len=pl.col("business_name").str.len_chars().mean().round(1),
      addr_len=pl.col("business_address").str.len_chars().mean().round(1), name_freq_mean=pl.col("name_freq").mean().round(2),
      addr_has_digit=(pl.col("business_address").str.contains(r"\d").mean() * 100).round(1)).sort("country", "single"))

print("\n=== 8. Test set: name/address script by source/country ===")
for nm in ["source1", "source2", "source3"]:
    df = rd(f"{D}/test/test_{nm}.tsv")
    t = df.with_columns(script=script_expr("business_name")).group_by("country", "script").len().with_columns(pct=(pl.col("len") / pl.col("len").sum().over("country") * 100).round(2)).sort("country", "len", descending=[False, True])
    print(nm); print(t)
