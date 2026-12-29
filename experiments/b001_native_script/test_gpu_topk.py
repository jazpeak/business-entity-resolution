import time, numpy as np, polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
from b001_lib import topk_search
D="/path/to/Entity/student_resource/dataset/train"
rd=lambda p: pl.read_csv(p,separator="\t",quote_char=None,infer_schema=False).fill_null("")
d=rd(f"{D}/train_source2.tsv").filter(pl.col("country")=="India")["business_name"].to_list()
q=rd(f"{D}/train_source1.tsv").filter(pl.col("country")=="India").sample(2000,seed=0)["business_name"].to_list()
t=time.time(); r,c,v,k=topk_search(q,d,"raw",(3,5),k=10); print(f"gpu path total {time.time()-t:.1f}s")
t=time.time()
vec=TfidfVectorizer(analyzer="char",ngram_range=(3,5),lowercase=False,sublinear_tf=True,dtype=np.float32)
X=vec.fit_transform([s.lower() for s in d]); Q=vec.transform([s.lower() for s in q])
M=sp_matmul_topn(Q,X.T.tocsr(),top_n=10,threshold=1e-6,sort=True,n_threads=32); print(f"sklearn path {time.time()-t:.1f}s")
gpu={(a,b) for a,b in zip(r,c)}; cpu={(i,j) for i in range(M.shape[0]) for j in M.indices[M.indptr[i]:M.indptr[i+1]]}
print(f"top10 overlap gpu vs sklearn: {len(gpu&cpu)/len(cpu)*100:.2f}%")
# are mismatches just ties at the rank-10 boundary?  compare each system's scores using sklearn's exact cosine
S = (Q @ X.T).tocsr()
def exact(i,j): return S[i,j]
tenth = {i: M.data[M.indptr[i+1]-1] for i in range(M.shape[0]) if M.indptr[i+1]>M.indptr[i]}
miss = gpu - cpu
gap = [tenth[i]-exact(i,j) for i,j in miss]
print(f"gpu-only pairs: {len(miss)}; |sklearn 10th score - sklearn score of gpu pair| median {np.median(np.abs(gap)):.2e}, max {np.max(np.abs(gap)):.2e}")
