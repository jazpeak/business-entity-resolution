import time, sys, numpy as np, torch, polars as pl, scipy.sparse as sp
sys.path.insert(0, "/path/to/Entity/experiments/b001_native_script")
from b001_lib import GpuIndex, counts, _tfidf
D = "/path/to/Entity/student_resource/dataset/train"
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
s1 = rd(f"{D}/train_source1.tsv").filter(pl.col("country") == "US")
aux = rd(f"{D}/train_source2.tsv").filter(pl.col("country") == "US").head(50_000)
idx = GpuIndex(s1["business_address"].to_list(), "raw", (3, 3), "cuda:0"); dev = "cuda:0"
t = time.time(); Xq = _tfidf(counts(aux["business_address"].to_list(), "raw", (3, 3)), idx.idf).tocoo(); print(f"tokenize+tfidf 50k: {time.time()-t:.1f}s")
keep = idx.remap[Xq.col] >= 0
Xq = sp.csr_matrix((Xq.data[keep], (Xq.row[keep], idx.remap[Xq.col[keep]])), shape=(Xq.shape[0], len(idx.used)))
T = {"build_qb": 0, "spmm": 0, "topk_dim0": 0, "topk_T": 0, "cpu": 0}
for s in range(0, 50_000, 512):
    t = time.time(); blk = Xq[s:s + 512].tocoo()
    qb = torch.zeros((len(idx.used), blk.shape[0]), device=dev)
    qb[torch.from_numpy(blk.col.astype(np.int64)).to(dev), torch.from_numpy(blk.row.astype(np.int64)).to(dev)] = torch.from_numpy(blk.data).to(dev)
    torch.cuda.synchronize(); T["build_qb"] += time.time() - t
    t = time.time(); S = torch.sparse.mm(idx.D, qb); torch.cuda.synchronize(); T["spmm"] += time.time() - t
    t = time.time(); v, i = torch.topk(S, 3, dim=0); torch.cuda.synchronize(); T["topk_dim0"] += time.time() - t
    t = time.time(); v2, i2 = torch.topk(S.T.contiguous(), 3, dim=1); torch.cuda.synchronize(); T["topk_T"] += time.time() - t
    t = time.time(); v.cpu().numpy(); T["cpu"] += time.time() - t
print({k: round(v, 2) for k, v in T.items()})

def topk_by_max(S, k):
    vs, is_ = [], []
    for j in range(k):
        v, i = S.max(dim=0)
        vs.append(v); is_.append(i)
        if j < k - 1:
            S.scatter_(0, i[None, :], float("-inf"))
    return torch.stack(vs), torch.stack(is_)
T2 = 0; mism = 0
for s in range(0, 50_000, 512):
    blk = Xq[s:s + 512].tocoo()
    qb = torch.zeros((len(idx.used), blk.shape[0]), device=dev)
    qb[torch.from_numpy(blk.col.astype(np.int64)).to(dev), torch.from_numpy(blk.row.astype(np.int64)).to(dev)] = torch.from_numpy(blk.data).to(dev)
    S = torch.sparse.mm(idx.D, qb); v, i = torch.topk(S, 3, dim=0)
    torch.cuda.synchronize(); t = time.time(); v2, i2 = topk_by_max(S, 3); torch.cuda.synchronize(); T2 += time.time() - t
    mism += (~torch.isclose(v, v2)).sum().item()
print(f"max-based top3: {T2:.2f}s  value mismatches {mism}")
