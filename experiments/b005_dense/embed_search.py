"""Embed train S1 + S2/S3 of a country with a (fine-tuned) e5 bi-encoder, then
  forward: holdout-sample S1 -> aux (per source) top-20
  reverse: every aux -> all S1 top-3
Outputs artifacts/{tag}/dense_fwd__{country}__{src}.parquet and dense_rev__{country}.parquet."""
import argparse, os, sys, time, numpy as np, polars as pl, torch
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample
from sentence_transformers import SentenceTransformer

ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--tag"); ap.add_argument("--country")
ap.add_argument("--device", default="cuda:0"); args = ap.parse_args()
OUT = f"artifacts/{args.tag}"; os.makedirs(OUT, exist_ok=True)
s1, aux, edges, split = load()
sample = stratified_sample(split, "holdout", 20000, seed=0).filter(pl.col("country") == args.country)   # = B002 holdout sample
S1c = s1.filter(pl.col("country") == args.country)
A = aux.filter(pl.col("country") == args.country)
text = lambda df: ("query: " + df["business_name"] + " | " + df["business_address"]).to_list()
model = SentenceTransformer(args.model, device=args.device); model.max_seq_length = 64
model.half()

def emb(df, name):
    path = f"{OUT}/emb_{name}__{args.country}.npy"
    if os.path.exists(path):
        return np.load(path)
    t = time.time()
    E = model.encode(text(df), batch_size=1024, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float16)
    np.save(path, E); print(f"embedded {name} {len(E):,} in {time.time()-t:.0f}s ({len(E)/(time.time()-t):,.0f}/s)", flush=True)
    return E

E_s1, E_aux = emb(S1c, "s1"), emb(A, "aux")
del model; torch.cuda.empty_cache()
dev = args.device

def topk_rows(Q, Dm, k, block):
    """Q (nq, d), Dm (nd, d) fp16 on GPU; exact inner-product top-k per query row."""
    out_i, out_v = [], []
    for s in range(0, Q.shape[0], block):
        S = Q[s:s + block] @ Dm.T                                  # (b, nd)
        if k <= 5:
            vs, ids = [], []
            for j in range(k):
                v, i = S.max(dim=1); vs.append(v); ids.append(i)
                if j < k - 1: S.scatter_(1, i[:, None], float("-inf"))
            v, i = torch.stack(vs, 1), torch.stack(ids, 1)
        else:
            v, i = torch.topk(S, k, dim=1)
        out_i.append(i.cpu().numpy()); out_v.append(v.float().cpu().numpy())
    return np.concatenate(out_i), np.concatenate(out_v)

# forward: holdout sample S1 -> aux of each source
pos = {e: i for i, e in enumerate(S1c["entity_id"].to_list())}
qi = np.array([pos[e] for e in sample["entity_id"].to_list()])
Q = torch.from_numpy(E_s1[qi]).to(dev)
for src in ["S2", "S3"]:
    path = f"{OUT}/dense_fwd__{args.country}__{src}.parquet"
    if os.path.exists(path): continue
    m = (A["src"] == src).to_numpy()
    Dm = torch.from_numpy(E_aux[m]).to(dev); ids = A.filter(pl.col("src") == src)["entity_id"]
    t = time.time(); I, V = topk_rows(Q, Dm, 20, 256)
    pl.DataFrame({"s1": np.repeat(sample["entity_id"].to_numpy(), 20), "a": ids.gather(I.ravel()),
                  "rank": np.tile(np.arange(1, 21, dtype=np.int32), len(I)), "score": V.ravel()}).write_parquet(path)
    print(f"forward {src}: {time.time()-t:.0f}s", flush=True); del Dm
# reverse: every aux -> all S1 top-3
path = f"{OUT}/dense_rev__{args.country}.parquet"
if not os.path.exists(path):
    Dm = torch.from_numpy(E_s1).to(dev); t = time.time(); I_all, V_all = [], []
    for s in range(0, len(E_aux), 500_000):
        I, V = topk_rows(torch.from_numpy(E_aux[s:s + 500_000]).to(dev), Dm, 3, 1024); I_all.append(I); V_all.append(V)
    I, V = np.concatenate(I_all), np.concatenate(V_all)
    pl.DataFrame({"a": np.repeat(A["entity_id"].to_numpy(), 3), "s1": S1c["entity_id"].gather(I.ravel()),
                  "rank": np.tile(np.arange(1, 4, dtype=np.int32), len(I)), "score": V.ravel()}).write_parquet(path)
    print(f"reverse all aux: {time.time()-t:.0f}s", flush=True)
