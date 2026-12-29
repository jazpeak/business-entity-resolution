"""Label-free check on TEST data per address view: forward-reverse top-1 agreement and first-number agreement, France vs US vs India."""
import re, sys, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/b001_native_script")
from b001_lib import GpuIndex
T = "/path/to/Entity/student_resource/dataset/test"
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
s1 = rd(f"{T}/test_source1.tsv"); aux = pl.concat([rd(f"{T}/test_source2.tsv"), rd(f"{T}/test_source3.tsv")])
num = lambda s: (re.search(r"\d+", s).group() if re.search(r"\d+", s) else None)
rows = []
for c in ["France", "US", "India"]:
    S = s1.filter(pl.col("country") == c); A = aux.filter(pl.col("country") == c); q = S.sample(3000, seed=0)
    for view in ["raw", "addr_abbr", "addr_numboost", "addr_abbr_numboost", "addr_numkey"]:
        idx = GpuIndex(A["business_address"].to_list(), view, (3, 3), "cuda:0")
        r, cc, v, k = next(idx.search(q["business_address"].to_list(), k=1, qblock=256)); del idx
        a_txt = A["business_address"].gather(cc); s_txt = q["business_address"].gather(r)
        ridx = GpuIndex(S["business_address"].to_list(), view, (3, 3), "cuda:0")
        rr, rc, _, _ = next(ridx.search(a_txt.to_list(), k=1, qblock=256)); del ridx
        agree = (q["entity_id"].gather(r).gather(rr) == S["entity_id"].gather(rc)).mean()
        n1, n2 = [num(x) for x in s_txt.to_list()], [num(x) for x in a_txt.to_list()]
        both = [(x, y) for x, y in zip(n1, n2) if x and y]
        rows.append({"country": c, "view": view, "fwd_rev_agree": agree, "top1_has_number": sum(1 for y in n2 if y) / len(n2),
                     "top1_same_first_number": sum(x == y for x, y in both) / max(1, len(both))})
        print(rows[-1], flush=True)
print(pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(3)))
