"""Does searching a 'fold world' index (records of ~20% of S1 + ~20% of unmatched aux) inflate recall vs the full index?"""
import os, time, numpy as np, polars as pl
from b001_lib import topk_search
D="/path/to/Entity/student_resource/dataset/train"; N=20000; SEED=0; W={"US":0.6,"India":0.4}
rd=lambda p: pl.read_csv(p,separator="\t",quote_char=None,infer_schema=False).fill_null("")
s1=rd(f"{D}/train_source1.tsv")
aux=pl.concat([rd(f"{D}/train_source2.tsv").with_columns(src=pl.lit("S2")),rd(f"{D}/train_source3.tsv").with_columns(src=pl.lit("S3"))])
gt=rd(f"{D}/train_ground_truth.tsv")
edges=(gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids").filter(pl.col("matched_entity_ids")!="").rename({"source1_entity_id":"s1","matched_entity_ids":"a"}))
card=gt.select(pl.col("source1_entity_id").alias("entity_id"),card=pl.when(pl.col("matched_entity_ids")=="").then(0).otherwise(pl.col("matched_entity_ids").str.split(",").list.len()))
s1c=s1.join(card,on="entity_id").with_columns(cbin=pl.col("card").clip(0,7))
quota=s1c.group_by("country","cbin").len().with_columns(q=(pl.col("len")/pl.col("len").sum().over("country")*N).round().cast(pl.Int64))
sample=(s1c.sample(fraction=1.0,shuffle=True,seed=SEED).with_columns(r=pl.int_range(pl.len()).over("country","cbin")).join(quota.select("country","cbin","q"),on=["country","cbin"]).filter(pl.col("r")<pl.col("q")))
# world = our sample + random other S1 up to 20% per country; aux = their true matches + 20% of unmatched aux
rng=np.random.default_rng(1)
others=s1c.join(sample.select("entity_id"),on="entity_id",how="anti")
world=[sample.select("entity_id","country")]
for c in ["US","India"]:
    n_need=int(0.2*s1c.filter(pl.col("country")==c).height)-sample.filter(pl.col("country")==c).height
    world.append(others.filter(pl.col("country")==c).sample(n_need,seed=2).select("entity_id","country"))
world=pl.concat(world)
owned=edges.join(world.select(pl.col("entity_id").alias("s1")),on="s1").select("a")
unmatched=aux.join(edges.select("a").rename({"a":"entity_id"}),on="entity_id",how="anti").sample(fraction=0.2,seed=3)
aux_world=pl.concat([aux.join(owned.rename({"a":"entity_id"}),on="entity_id",how="semi"),unmatched])
truth=edges.join(sample.select(pl.col("entity_id").alias("s1"),"country"),on="s1")
ART="artifacts_world"; os.makedirs(ART,exist_ok=True)
for field,ng,name in [("business_name",(3,5),"name_raw"),("business_address",(3,3),"addr_raw")]:
    for c in ["US","India"]:
        q=sample.filter(pl.col("country")==c)
        for src in ["S2","S3"]:
            p=f"{ART}/{name}__{c}__{src}.parquet"
            if os.path.exists(p): continue
            d=aux_world.filter((pl.col("country")==c)&(pl.col("src")==src)); t=time.time()
            r,cc,v,k=topk_search(q[field].to_list(),d[field].to_list(),"raw",ng,k=20)
            pl.DataFrame({"s1":q["entity_id"].gather(r),"a":d["entity_id"].gather(cc),"rank":k}).write_parquet(p)
            print(f"{name} {c} {src}: index {d.height:,} (full index {aux.filter((pl.col('country')==c)&(pl.col('src')==src)).height:,}) {time.time()-t:.0f}s",flush=True)
def ev(art,K):
    C=pl.concat([pl.read_parquet(f"{art}/{f}").filter(pl.col("rank")<=K).select("s1","a") for f in os.listdir(art) if f.startswith(("name_raw__","addr_raw__"))]).unique()
    hit=truth.join(C.with_columns(found=pl.lit(True)),on=["s1","a"],how="left").with_columns(pl.col("found").fill_null(False))
    per=(sample.select(pl.col("entity_id").alias("s1"),"country","card").join(hit.group_by("s1").agg(t=pl.col("found").sum()),on="s1",how="left")
         .join(C.group_by("s1").agg(n=pl.len()),on="s1",how="left").with_columns(pl.col("t").fill_null(0),pl.col("n").fill_null(0))
         .with_columns(f=pl.when(pl.col("card")==0).then(1.0).otherwise(1.25*pl.col("t")/(1.25*pl.col("t")+0.25*(pl.col("card")-pl.col("t"))))))
    rec=sum(W[c]*hit.filter(pl.col("country")==c)["found"].mean()*100 for c in W); orc=sum(W[c]*per.filter(pl.col("country")==c)["f"].mean() for c in W)
    cand=sum(W[c]*per.filter(pl.col("country")==c)["n"].mean() for c in W)
    return rec,orc,cand
for K in [10,20]:
    for lab,art in [("full index (test-like)","artifacts_n20000"),("20% world index (teammate-style)",ART)]:
        rec,orc,cand=ev(art,K); print(f"B0 raw K{K:<3} {lab:34} recall {rec:6.2f}%  oracle {orc:.5f}  cand/S1 {cand:.2f}")
