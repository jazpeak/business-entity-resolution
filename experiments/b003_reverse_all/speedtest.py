import time, sys, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/b001_native_script")
from b001_lib import GpuIndex
D = "/path/to/Entity/student_resource/dataset/train"
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
s1 = rd(f"{D}/train_source1.tsv").filter(pl.col("country") == "US")
aux = rd(f"{D}/train_source2.tsv").filter(pl.col("country") == "US").head(100_000)
for field, view, ng in [("business_name", "norm", (3, 5)), ("business_address", "raw", (3, 3))]:
    t = time.time(); idx = GpuIndex(s1[field].to_list(), view, ng, "cuda:0"); tb = time.time() - t
    for qb in [256, 1024]:
        t = time.time(); n = sum(len(r) for r, *_ in idx.search(aux[field].to_list(), k=3, qblock=qb)); ts = time.time() - t
        print(f"{field} build {tb:.0f}s | qblock {qb}: 100k queries {ts:.1f}s -> {100_000/ts:,.0f} q/s | used cols {len(idx.used):,}", flush=True)
    del idx
