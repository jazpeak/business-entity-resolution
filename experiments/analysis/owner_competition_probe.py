"""How often does a matched aux record have a near-tied *other* S1 owner candidate?
Compares the full S1 population (what test decoding sees) to a 10k-S1 cohort (what a 10k validation sees)."""
import polars as pl, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
D = "/path/to/Entity/student_resource/dataset"
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
s1 = rd(f"{D}/train/train_source1.tsv")
aux = pl.concat([rd(f"{D}/train/train_source2.tsv"), rd(f"{D}/train/train_source3.tsv")])
gt = rd(f"{D}/train/train_ground_truth.tsv")
E = (gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
     .filter(pl.col("matched_entity_ids") != "").rename({"source1_entity_id": "s1", "matched_entity_ids": "a"}))
txt = lambda df: (df["business_name"] + " | " + df["business_address"]).str.to_lowercase().to_list()
rng = np.random.default_rng(0)
for country in ["US", "India"]:
    S = s1.filter(pl.col("country") == country)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, dtype=np.float32, sublinear_tf=True)
    XS = vec.fit_transform(txt(S))
    idx = {e: i for i, e in enumerate(S["entity_id"].to_list())}
    Ec = E.filter(pl.col("s1").is_in(S["entity_id"].implode())).sample(20000, seed=1)
    A = Ec.join(aux, left_on="a", right_on="entity_id")
    XA = vec.transform(txt(A))
    top = sp_matmul_topn(XA, XS.T.tocsr(), top_n=20, threshold=0.0, n_threads=32, sort=True)
    owner = np.array([idx[x] for x in A["s1"].to_list()])
    own_sc = np.asarray(XA.multiply(XS[owner]).sum(1)).ravel()
    best_other = np.zeros(len(owner), np.float32); owner_rank1 = np.zeros(len(owner), bool)
    for r in range(len(owner)):
        cols = top.indices[top.indptr[r]:top.indptr[r+1]]; vals = top.data[top.indptr[r]:top.indptr[r+1]]
        m = cols != owner[r]
        best_other[r] = vals[m].max() if m.any() else 0.0
        owner_rank1[r] = len(cols) > 0 and cols[0] == owner[r]
    gap = own_sc - best_other
    frac10k = 10000 / S.height
    print(f"\n{country}: S1 pool {S.height:,}, sampled positive aux {len(owner):,}")
    print(f"  owner is lexical top-1 among ALL S1: {owner_rank1.mean()*100:.1f}%")
    for d in [0.02, 0.05, 0.10, 0.20]:
        full = (gap < d).mean()
        print(f"  another S1 within {d:.2f} of owner (or above): full population {full*100:5.1f}%  | 10k cohort ≈ {full*frac10k*100:5.2f}%")
    print(f"  median owner-vs-best-other gap: {np.median(gap):.3f}")
