"""Label-free check of the fine-tuned dense model on TEST France, calibrated on TRAIN US/India (where labels exist).

Per sampled S1 (3,000 per country): dense top-1 aux (S2+S3 of the same country) and its score, top1-top2 margin,
mutual best match (the aux's own top-1 S1 is this S1), same first house number. For US/India we also report how often
the top-1 / mutual top-1 is a TRUE match, which tells us how to read the France proxy numbers.
"""
import os, re, sys, time
import numpy as np
import polars as pl
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, stratified_sample, rd  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

MODEL = "/path/to/Entity/experiments/b005_dense/models/e5b_dev_v1"
EMB = "/path/to/Entity/experiments/b005_dense/artifacts/e5b_dev_v1"
TEST = "/path/to/Entity/student_resource/dataset/test"
OUT = "artifacts"; os.makedirs(OUT, exist_ok=True)
dev = "cuda:0"
num = lambda s: (m.group() if (m := re.search(r"\d+", s)) else None)
text = lambda df: ("query: " + df["business_name"] + " | " + df["business_address"]).to_list()


def proxy(country, S1c, A, E_s1, E_aux, q_ids, truth=None):
    pos = {e: i for i, e in enumerate(S1c["entity_id"].to_list())}
    qi = np.array([pos[e] for e in q_ids])
    Es1 = torch.from_numpy(E_s1).to(dev).half(); Ea = torch.from_numpy(E_aux).to(dev).half()
    V, I, B = [], [], []
    for s in range(0, len(qi), 250):                                       # chunked: 250 x n_aux scores at a time
        sc = Es1[torch.from_numpy(qi[s:s + 250]).to(dev)] @ Ea.T
        v, i = torch.topk(sc, 2, dim=1)
        B.append((Ea[i[:, 0]] @ Es1.T).argmax(dim=1).cpu().numpy())         # top-1 aux's own best S1
        V.append(v.float().cpu().numpy()); I.append(i.cpu().numpy()); del sc
    v, i, back = np.concatenate(V), np.concatenate(I), np.concatenate(B)
    mutual = back == qi
    s_addr = S1c["business_address"].gather(qi).to_list(); a_addr = A["business_address"].gather(i[:, 0]).to_list()
    pairs = [(num(x), num(y)) for x, y in zip(s_addr, a_addr)]
    both = [(x, y) for x, y in pairs if x and y]
    r = {"country": country, "top1_score_median": float(np.median(v[:, 0])), "margin_1_2_median": float(np.median(v[:, 0] - v[:, 1])),
         "mutual_best_rate": float(mutual.mean()), "top1_same_house_number": sum(x == y for x, y in both) / max(1, len(both))}
    if truth is not None:
        top1 = pl.DataFrame({"s1": q_ids, "a": A["entity_id"].gather(i[:, 0]), "mutual": mutual})
        top1 = top1.join(truth.with_columns(t=pl.lit(True)), on=["s1", "a"], how="left").with_columns(pl.col("t").fill_null(False))
        r["P(top1 is true match)"] = top1["t"].mean()
        r["P(true | mutual)"] = top1.filter(pl.col("mutual"))["t"].mean()
        r["P(true | not mutual)"] = top1.filter(~pl.col("mutual"))["t"].mean()
    del Es1, Ea; torch.cuda.empty_cache()
    return r


t0 = time.time(); rows = []
s1, aux, edges, split = load()
hold = stratified_sample(split, "holdout", 3000, seed=7)
for c in ["US", "India"]:                                             # calibration: train, labelled
    S1c, A = s1.filter(pl.col("country") == c), aux.filter(pl.col("country") == c)
    q_ids = hold.filter((pl.col("country") == c) & (pl.col("card") > 0))["entity_id"].to_list()   # singletons have no true top-1
    rows.append(proxy(f"{c} (train, labelled)", S1c, A, np.load(f"{EMB}/emb_s1__{c}.npy"), np.load(f"{EMB}/emb_aux__{c}.npy"), q_ids, edges))
    print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)

# test France: embed once (cached)
ts1 = rd(f"{TEST}/test_source1.tsv").filter(pl.col("country") == "France")
taux = pl.concat([rd(f"{TEST}/test_source2.tsv"), rd(f"{TEST}/test_source3.tsv")]).filter(pl.col("country") == "France")
p1, p2 = f"{OUT}/emb_test_s1__France.npy", f"{OUT}/emb_test_aux__France.npy"
if not (os.path.exists(p1) and os.path.exists(p2)):
    m = SentenceTransformer(MODEL, device=dev); m.max_seq_length = 64; m.half()
    enc = lambda df: m.encode(text(df), batch_size=1024, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
    np.save(p1, enc(ts1)); np.save(p2, enc(taux)); del m
    print(f"embedded test France {ts1.height:,} S1 + {taux.height:,} aux, {time.time()-t0:.0f}s", flush=True)
q_ids = ts1.sample(3000, seed=7)["entity_id"].to_list()
rows.append(proxy("France (test, unlabelled)", ts1, taux, np.load(p1), np.load(p2), q_ids))
print(rows[-1], flush=True)
T = pl.DataFrame(rows)
T.write_csv(f"{OUT}/france_dense_check.csv")
pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220)
print(T.with_columns(pl.col(pl.Float64).round(3)))
