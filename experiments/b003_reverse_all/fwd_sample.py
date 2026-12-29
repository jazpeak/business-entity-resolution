"""Forward top-20 streams for a stratified S1 sample of a split (dev sample = re-ranker training data)."""
import argparse, os, sys, time, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample
from b001_lib import GpuIndex

FWD = {"name_norm": ("business_name", "norm", (3, 5), False),
       "addr_raw": ("business_address", "raw", (3, 3), False),
       "name_skel_native": ("business_name", "skel", (3, 4), True)}
ap = argparse.ArgumentParser(); ap.add_argument("--country"); ap.add_argument("--split", default="dev")
ap.add_argument("--n", type=int, default=20000); ap.add_argument("--device", default="cuda:0"); args = ap.parse_args()
os.makedirs("artifacts", exist_ok=True)
s1, aux, edges, split = load()
smp = stratified_sample(split, args.split, args.n, seed=1).filter(pl.col("country") == args.country)
smp.write_parquet(f"artifacts/sample__{args.split}__{args.country}.parquet")
q = s1.join(smp.select("entity_id"), on="entity_id")
for name, (field, view, ng, native_only) in FWD.items():
    for src in ["S2", "S3"]:
        out = f"artifacts/fwd_{args.split}__{name}__{args.country}__{src}.parquet"
        if os.path.exists(out):
            continue
        d = aux.filter((pl.col("country") == args.country) & (pl.col("src") == src))
        if native_only:
            d = d.filter(pl.col("native"))
        if d.height == 0:
            continue
        t = time.time(); idx = GpuIndex(d[field].to_list(), view, ng, args.device)
        parts = [pl.DataFrame({"s1": q["entity_id"].gather(r), "a": d["entity_id"].gather(c), "rank": k, "score": v})
                 for r, c, v, k in idx.search(q[field].to_list(), k=20, qblock=256)]
        pl.concat(parts).write_parquet(out); del idx
        print(f"{name:17} {args.country:6} {src}: {q.height:,} q x {d.height:,} docs {time.time()-t:.0f}s", flush=True)
