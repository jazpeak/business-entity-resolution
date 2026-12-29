"""Reverse search for EVERY train aux record of a country: aux -> all S1 of that country, top-3, per channel.
Output: artifacts/rev__{channel}__{country}.parquet with (a, s1, rank, score)."""
import argparse, os, sys, time, numpy as np, polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load
from b001_lib import GpuIndex

CH = {"name_norm": ("business_name", "norm", (3, 5), False),
      "addr_raw": ("business_address", "raw", (3, 3), False),
      "name_skel_native": ("business_name", "skel", (3, 4), True)}
ap = argparse.ArgumentParser(); ap.add_argument("--country"); ap.add_argument("--channels", default="name_norm,addr_raw,name_skel_native")
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--k", type=int, default=3); args = ap.parse_args()
os.makedirs("artifacts", exist_ok=True)
s1, aux, edges, split = load()
S1c = s1.filter(pl.col("country") == args.country)
for ch in args.channels.split(","):
    out = f"artifacts/rev__{ch}__{args.country}.parquet"
    if os.path.exists(out):
        continue
    field, view, ng, native_only = CH[ch]
    q = aux.filter(pl.col("country") == args.country)
    if native_only:
        q = q.filter(pl.col("native"))
    if q.height == 0:
        continue
    t = time.time(); idx = GpuIndex(S1c[field].to_list(), view, ng, args.device); tb = time.time() - t
    parts = []
    for r, c, v, k in idx.search(q[field].to_list(), k=args.k):
        parts.append(pl.DataFrame({"a": q["entity_id"].gather(r), "s1": S1c["entity_id"].gather(c), "rank": k, "score": v}))
    pl.concat(parts).write_parquet(out)
    print(f"{ch:17} {args.country:6} {q.height:>9,} aux -> {S1c.height:,} S1  build {tb:.0f}s  total {time.time()-t:.0f}s", flush=True)
    del idx
