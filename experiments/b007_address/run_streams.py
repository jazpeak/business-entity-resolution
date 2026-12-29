"""B007 streams for new address views: forward top-20 for the holdout sample (= B002 sample) and reverse top-2 for EVERY train aux."""
import argparse, os, sys, time, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample
from b001_lib import GpuIndex

VIEWS = ["addr_abbr", "addr_numboost", "addr_abbr_numboost", "addr_numkey"]
ap = argparse.ArgumentParser(); ap.add_argument("--country"); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--views", default=",".join(VIEWS)); args = ap.parse_args()
os.makedirs("artifacts", exist_ok=True)
s1, aux, edges, split = load()
hold = stratified_sample(split, "holdout", 20000, seed=0).filter(pl.col("country") == args.country)
q = s1.join(hold.select("entity_id"), on="entity_id")
S1c = s1.filter(pl.col("country") == args.country)
A = aux.filter(pl.col("country") == args.country)
F = "business_address"
for view in args.views.split(","):
    for src in ["S2", "S3"]:
        out = f"artifacts/fwd__{view}__{args.country}__{src}.parquet"
        if os.path.exists(out): continue
        d = A.filter(pl.col("src") == src); t = time.time()
        idx = GpuIndex(d[F].to_list(), view, (3, 3), args.device)
        pl.concat([pl.DataFrame({"s1": q["entity_id"].gather(r), "a": d["entity_id"].gather(c), "rank": k, "score": v})
                   for r, c, v, k in idx.search(q[F].to_list(), k=20, qblock=256)]).write_parquet(out); del idx
        print(f"fwd {view:20} {args.country} {src} {time.time()-t:.0f}s", flush=True)
    out = f"artifacts/rev__{view}__{args.country}.parquet"
    if os.path.exists(out): continue
    t = time.time(); idx = GpuIndex(S1c[F].to_list(), view, (3, 3), args.device)
    pl.concat([pl.DataFrame({"a": A["entity_id"].gather(r), "s1": S1c["entity_id"].gather(c), "rank": k, "score": v})
               for r, c, v, k in idx.search(A[F].to_list(), k=2)]).write_parquet(out); del idx
    print(f"rev {view:20} {args.country} {A.height:,} aux {time.time()-t:.0f}s", flush=True)
