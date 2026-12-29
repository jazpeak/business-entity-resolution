"""Label-free: blocker nearest neighbours for test S1 (France vs US vs India): examples + score/margin distributions,
and forward-reverse agreement (does the aux's own best S1 point back?)."""
import sys, numpy as np, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/b001_native_script")
from b001_lib import GpuIndex
T = "/path/to/Entity/student_resource/dataset/test"
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(70)
s1 = rd(f"{T}/test_source1.tsv")
aux = pl.concat([rd(f"{T}/test_source2.tsv"), rd(f"{T}/test_source3.tsv")])
CH = {"name_norm": ("business_name", "norm", (3, 5)), "addr_raw": ("business_address", "raw", (3, 3))}
rows, examples = [], {}
for c in ["France", "US", "India"]:
    S = s1.filter(pl.col("country") == c); A = aux.filter(pl.col("country") == c)
    q = S.sample(3000, seed=0)
    for ch, (f, v, ng) in CH.items():
        idx = GpuIndex(A[f].to_list(), v, ng, "cuda:0")
        r, cc, sc, k = next(idx.search(q[f].to_list(), k=5, qblock=256))
        fw = pl.DataFrame({"s1": q["entity_id"].gather(r), "a": A["entity_id"].gather(cc), "rank": k, "score": sc})
        del idx
        # reverse agreement: for each forward top-1 aux, is this S1 its best S1?
        top1 = fw.filter(pl.col("rank") == 1).join(A.select(pl.col("entity_id").alias("a"), f), on="a")
        ridx = GpuIndex(S[f].to_list(), v, ng, "cuda:0")
        rr, rc, rs, rk = next(ridx.search(top1[f].to_list(), k=1, qblock=256)); del ridx
        agree = (top1["s1"].gather(rr) == S["entity_id"].gather(rc)).mean()
        wide = fw.pivot(on="rank", index="s1", values="score")
        rows.append({"country": c, "channel": ch, "top1_median": wide["1"].median(), "top1_p10": wide["1"].quantile(0.1),
                     "top5_median": wide["5"].median(), "margin_1_5_median": (wide["1"] - wide["5"]).median(),
                     "margin_1_2_median": (wide["1"] - wide["2"]).median(), "fwd_rev_agree_top1": agree})
        if c == "France":
            examples[ch] = (fw.filter(pl.col("rank") <= 3)
                              .join(S.select(pl.col("entity_id").alias("s1"), n1="business_name", a1="business_address"), on="s1")
                              .join(A.select(pl.col("entity_id").alias("a"), n2="business_name", a2="business_address"), on="a"))
print(pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(3)))
for ch, ex in examples.items():
    ids = ex["s1"].unique().sample(6, seed=3)
    print(f"\n=== France examples, channel {ch}: top-3 neighbours of 6 S1 ===")
    print(ex.filter(pl.col("s1").is_in(ids.implode())).sort("s1", "rank").select("rank", pl.col("score").round(3), "n1", "n2", "a1", "a2"))
