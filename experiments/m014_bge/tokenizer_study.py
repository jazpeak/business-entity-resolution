"""M014 part 1: tokenizer coverage per script / country for mDeBERTa-v3-base (current CE), bge-reranker-v2-m3 and mmBERT-base.
Per slice: unknown-token rate, tokens per character, and share of CE input pairs longer than 128 tokens (our max length)."""
import sys, unicodedata
from collections import Counter
import polars as pl
from transformers import AutoTokenizer
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, rd  # noqa: E402
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220)

TOK = {"mDeBERTa-v3-base (current)": ("/path/to/Entity/experiments/m002_mdeberta/model_base", False),
       "bge-reranker-v2-m3": ("/path/to/Entity/experiments/m014_bge/model_base", True),
       "mmBERT-base": ("jhu-clsp/mmBERT-base", True)}
def script(s):
    c = Counter()
    for ch in s:
        if ch.isalpha():
            n = unicodedata.name(ch, "")
            c[n.split(" ")[0] if n else "?"] += 1
    if not c: return "none"
    top = c.most_common(1)[0][0]
    return {"LATIN": "Latin"}.get(top, top.title())

s1, aux, edges, _ = load()
T = "/path/to/Entity/student_resource/dataset/test"
fr1 = rd(f"{T}/test_source1.tsv").filter(pl.col("country") == "France").select("business_name", "business_address")
fr2 = pl.concat([rd(f"{T}/test_source2.tsv"), rd(f"{T}/test_source3.tsv")]).filter(pl.col("country") == "France").select("business_name", "business_address")
# true pairs (so pair lengths are realistic), labelled by the aux name's script
pairs = (edges.sample(400_000, seed=1).join(s1.select(s1="entity_id", country="country", n1="business_name", a1="business_address"), on="s1")
              .join(aux.select(a="entity_id", n2="business_name", a2="business_address"), on="a"))
pairs = pairs.with_columns(scr=pl.col("n2").map_elements(script, return_dtype=pl.Utf8))
pairs = pairs.with_columns(slice=pl.when(pl.col("scr") == "Latin").then(pl.col("country") + " Latin").otherwise(pl.col("country") + " " + pl.col("scr")))
cnt = pairs.group_by("slice").len().sort("len", descending=True); print(cnt)
slices = [s for s, n in cnt.iter_rows() if n >= 200]
samp = pl.concat([pairs.filter(pl.col("slice") == s).head(2000) for s in slices])
frp = pl.DataFrame({"slice": ["France (test, S1 vs aux text)"] * 2000, "n1": fr1["business_name"][:2000], "a1": fr1["business_address"][:2000],
                    "n2": fr2["business_name"][:2000], "a2": fr2["business_address"][:2000]})
samp = pl.concat([samp.select("slice", "n1", "a1", "n2", "a2"), frp])

rows = []
for tname, (path, fast) in TOK.items():
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=fast)
    unk = tok.unk_token_id
    for sl in samp["slice"].unique(maintain_order=True).to_list():
        d = samp.filter(pl.col("slice") == sl)
        A = [f"name: {x} | address: {y}" for x, y in zip(d["n1"], d["a1"])]; Bt = [f"name: {x} | address: {y}" for x, y in zip(d["n2"], d["a2"])]
        enc = tok(A, Bt, truncation=False)["input_ids"]
        side = tok(Bt, add_special_tokens=False)["input_ids"]
        n_tok = sum(len(x) for x in side); n_chr = sum(len(x) for x in Bt)
        rows.append({"tokenizer": tname, "slice": sl, "pairs": d.height, "unk_per_1k_tokens": round(1000 * sum(t == unk for x in side for t in x) / max(n_tok, 1), 2),
                     "tokens_per_char": round(n_tok / max(n_chr, 1), 3), "pairs_over_128_pct": round(100 * sum(len(x) > 128 for x in enc) / len(enc), 2)})
R = pl.DataFrame(rows)
print(R.pivot(on="tokenizer", index="slice", values="unk_per_1k_tokens").sort("slice")); print("^ unknown tokens per 1,000 (aux side)")
print(R.pivot(on="tokenizer", index="slice", values="tokens_per_char").sort("slice")); print("^ tokens per character (lower = better compression)")
print(R.pivot(on="tokenizer", index="slice", values="pairs_over_128_pct").sort("slice")); print("^ % of CE input pairs longer than 128 tokens (truncated at our max length)")
R.write_csv("tokenizer_study.csv")
