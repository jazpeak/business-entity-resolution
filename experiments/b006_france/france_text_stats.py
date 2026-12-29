"""Label-free analysis of test France (vs test US / India): noise patterns per source."""
import polars as pl
T = "/path/to/Entity/student_resource/dataset/test"
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(80)
src = {s: rd(f"{T}/test_source{s[-1]}.tsv").with_columns(src=pl.lit(s)) for s in ["S1", "S2", "S3"]}
allt = pl.concat(src.values())
n, a = pl.col("business_name"), pl.col("business_address")
stats = {
    "addr_uppercase": (a.str.to_uppercase() == a) & a.str.contains(r"\p{L}"),
    "name_uppercase": (n.str.to_uppercase() == n) & n.str.contains(r"\p{L}"),
    "name_lowercase": (n.str.to_lowercase() == n) & n.str.contains(r"\p{L}"),
    "addr_empty": a == "",
    "addr_<NULL>": a.str.contains("<NULL>", literal=True),
    "name_accented": n.str.contains(r"[À-ÿ]"),
    "addr_accented": a.str.contains(r"[À-ÿ]"),
    "name_domain": n.str.contains(r"^\S+\.(com|fr|net|org|eu|io)$"),
    "name_leading_junk": n.str.contains(r"^[^\p{L}\p{N}(]+"),
    "name_dba/t/a": n.str.contains(r"(?i)\b(d\.?b\.?a\.?|d/b/a|t/a)\b"),
    "addr_has_digit": a.str.contains(r"\d"),
    "addr_bis/ter": a.str.contains(r"(?i)\b(bis|ter)\b"),
}
print(allt.group_by("country", "src").agg(pl.len(), *[(e.mean() * 100).round(1).alias(k) for k, e in stats.items()]).sort("country", "src"))

fr = allt.filter(pl.col("country") == "France")
print("\n=== France: street-type tokens per source (share of addresses containing the token) ===")
street = {"rue": r"(?i)\brue\b", "r.": r"(?i)\br\.", "avenue": r"(?i)\bavenue\b", "av/av.": r"(?i)\bav\b\.?", "boulevard": r"(?i)\bboulevard\b",
          "bd": r"(?i)\bbd\b", "place": r"(?i)\bplace\b", "pl": r"(?i)\bpl\b\.?", "chemin": r"(?i)\bchemin\b", "che/chem": r"(?i)\bche?m?\b\.?",
          "impasse": r"(?i)\bimpasse\b", "imp": r"(?i)\bimp\b", "allée": r"(?i)\ball[ée]e\b", "all": r"(?i)\ball\b", "route": r"(?i)\broute\b",
          "rte": r"(?i)\brte\b", "square": r"(?i)\bsquare\b", "sq": r"(?i)\bsq\b", "quai": r"(?i)\bquai\b", "cours": r"(?i)\bcours\b",
          "saint/sainte": r"(?i)\bsainte?\b", "st/ste": r"(?i)\bste?\b"}
print(fr.group_by("src").agg(*[(a.str.contains(p).mean() * 100).round(1).alias(k) for k, p in street.items()]).sort("src"))
print("\n=== France: legal forms in names per source ===")
legal = {k: rf"(?i)\b{k}\b" for k in ["sarl", "sas", "sasu", "eurl", "sa", "sci", "snc", "scp", "selarl", "groupe", "fils", "cie", "et", "&"]}
legal["&"] = r"&"
print(fr.group_by("src").agg(*[(n.str.contains(p).mean() * 100).round(1).alias(k) for k, p in legal.items()]).sort("src"))
print("\n=== France: address structure ===")
parts = a.str.split(", ")
print(fr.filter(a != "").group_by("src").agg(n_parts=parts.list.len().mean().round(2),
      starts_with_number=(a.str.contains(r"^\d") .mean() * 100).round(1),
      number_last_part=(parts.list.last().str.contains(r"\d").mean() * 100).round(1)).sort("src"))
city = fr.filter(pl.col("src") == "S1").with_columns(city=parts.list.get(-2, null_on_oob=True), region=parts.list.last())
print("\nS1 France: distinct cities", city["city"].n_unique(), "| distinct regions", city["region"].n_unique())
print(city.group_by("city").len().sort("len", descending=True).head(15))
print(city.group_by("region").len().sort("len", descending=True).head(15))
print("\n=== random France records per source ===")
for s in ["S1", "S2", "S3"]:
    print(s); print(fr.filter(pl.col("src") == s).sample(10, seed=4).select("business_name", "business_address"))
