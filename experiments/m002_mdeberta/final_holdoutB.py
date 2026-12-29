"""One-shot frozen holdoutB evaluation for M002."""
import hashlib, sys
import lightgbm as lgb
import numpy as np
import polars as pl
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, COUNTRIES

F=["p","ce_logit","ce_prob","ce_rank","p_x_ce","p_minus_ce"]
def winners(S, score):
    X=S.with_columns(r=pl.col(score).rank("ordinal",descending=True).over("a")); b=X.filter(pl.col("r")==1)
    q=X.filter(pl.col("r")==2).select("a",p2=score)
    return b.join(q,on="a",how="left").with_columns(pl.col("p2").fill_null(0.0))
def decode(W, score, tau, delta): return W.filter((pl.col(score)>=tau)&(pl.col(score)-pl.col("p2")>=delta)).select("s1","a")
def metric(acc,pop,edges):
    tp=acc.join(edges,on=["s1","a"],how="semi").group_by("s1").agg(t=pl.len()); k=acc.group_by("s1").agg(k=pl.len())
    x=pop.join(tp,on="s1",how="left").join(k,on="s1",how="left").with_columns(pl.col("t").fill_null(0),pl.col("k").fill_null(0))
    x=x.with_columns(f=pl.when((pl.col("card")==0)&(pl.col("k")==0)).then(1.).when(pl.col("t")==0).then(0.).otherwise(1.25*pl.col("t")/(1.25*pl.col("t")+.25*(pl.col("card")-pl.col("t"))+(pl.col("k")-pl.col("t")))))
    return {"f05":x["f"].mean(),"precision":x["t"].sum()/x["k"].sum(),"recall":x["t"].sum()/x["card"].sum(),"singleton_acc":x.filter(pl.col("card")==0)["f"].mean(),**{f"f05_{c}":x.filter(pl.col("country")==c)["f"].mean() for c in COUNTRIES}}
s1,aux,edges,split=load(); pop=split.filter(pl.col("split")=="holdout").select(pl.col("source1_entity_id").alias("s1"),"card","country").filter(pl.col("s1").map_elements(lambda x:int(hashlib.sha1(x.encode()).hexdigest()[8:16],16)%2==1,return_dtype=pl.Boolean))
base=pl.read_parquet("../m001_pipeline/artifacts/scored_pairs.parquet").select("s1","a","p")
meta=pl.read_parquet("artifacts/ce_candidates.parquet",columns=["s1","a","ce_rank"]); ce=pl.read_parquet("artifacts/ce_holdoutB.parquet").join(meta,on=["s1","a"]).join(base,on=["s1","a"])
ce=ce.with_columns(ce_prob=1/(1+(-pl.col("ce_logit")).exp()),p_x_ce=pl.col("p")/(1+(-pl.col("ce_logit")).exp()),p_minus_ce=pl.col("p")-1/(1+(-pl.col("ce_logit")).exp()))
fusion=lgb.Booster(model_file="artifacts/lgbm_fusion_A1a.txt"); ce=ce.with_columns(pf=pl.Series(fusion.predict(ce.select(F).to_numpy().astype(np.float32))))
comp=pl.read_parquet("artifacts/ce_dev_competitors_B_scores.parquet").join(meta,on=["s1","a"]).join(base,on=["s1","a"])
comp=comp.with_columns(ce_prob=1/(1+(-pl.col("ce_logit")).exp()),p_x_ce=pl.col("p")/(1+(-pl.col("ce_logit")).exp()),p_minus_ce=pl.col("p")-1/(1+(-pl.col("ce_logit")).exp()))
comp=comp.with_columns(pf=pl.Series(fusion.predict(comp.select(F).to_numpy().astype(np.float32))))
fused=pl.concat([ce.select("s1","a","pf"),comp.select("s1","a","pf")])
S=base.join(fused,on=["s1","a"],how="left").with_columns(pl.col("pf").fill_null(pl.col("p")))
rows=[{"system":"M001","tau":.6,"delta":.3,**metric(decode(winners(S,"p"),"p",.6,.3),pop,edges)},
      {"system":"M002 mDeBERTa fusion","tau":.5,"delta":.4,**metric(decode(winners(S,"pf"),"pf",.5,.4),pop,edges)}]
out=pl.DataFrame(rows); out.write_csv("artifacts/final_holdoutB.csv"); print(out)
