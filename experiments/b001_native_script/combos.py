"""Evaluate extra stream combinations from the cached B001 artifacts (same sample/metric as the notebook)."""
import polars as pl, os
ART="artifacts_n20000"; D="/path/to/Entity/student_resource/dataset/train"; N=20000; SEED=0; W={"US":0.6,"India":0.4}
rd=lambda p: pl.read_csv(p,separator="\t",quote_char=None,infer_schema=False).fill_null("")
NONLATIN=r"[^\p{Latin}\p{Common}\p{Inherited}\s]"
s1=rd(f"{D}/train_source1.tsv")
aux=pl.concat([rd(f"{D}/train_source2.tsv").with_columns(src=pl.lit("S2")),rd(f"{D}/train_source3.tsv").with_columns(src=pl.lit("S3"))])
aux=aux.select("entity_id","src",native=pl.col("business_name").str.contains(NONLATIN))
gt=rd(f"{D}/train_ground_truth.tsv")
edges=(gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids").filter(pl.col("matched_entity_ids")!="").rename({"source1_entity_id":"s1","matched_entity_ids":"a"}))
card=gt.select(pl.col("source1_entity_id").alias("entity_id"),card=pl.when(pl.col("matched_entity_ids")=="").then(0).otherwise(pl.col("matched_entity_ids").str.split(",").list.len()))
s1c=s1.join(card,on="entity_id").with_columns(cbin=pl.col("card").clip(0,7))
quota=s1c.group_by("country","cbin").len().with_columns(q=(pl.col("len")/pl.col("len").sum().over("country")*N).round().cast(pl.Int64))
sample=(s1c.sample(fraction=1.0,shuffle=True,seed=SEED).with_columns(r=pl.int_range(pl.len()).over("country","cbin")).join(quota.select("country","cbin","q"),on=["country","cbin"]).filter(pl.col("r")<pl.col("q")))
truth=edges.join(sample.select(pl.col("entity_id").alias("s1"),"country"),on="s1").join(aux.rename({"entity_id":"a"}),on="a")
S={}
for f in os.listdir(ART):
    if f.endswith(".parquet"):
        n=f.split("__")[0]; S.setdefault(n,[]).append(pl.read_parquet(f"{ART}/{f}"))
S={k:pl.concat(v) for k,v in S.items()}
def ev(label,spec):
    C=pl.concat([S[n].filter(pl.col("rank")<=k).select("s1","a") for n,k in spec.items()]).unique()
    hit=truth.join(C.with_columns(found=pl.lit(True)),on=["s1","a"],how="left").with_columns(pl.col("found").fill_null(False))
    per=(sample.select(pl.col("entity_id").alias("s1"),"country","card").join(hit.group_by("s1").agg(t=pl.col("found").sum()),on="s1",how="left")
         .join(C.group_by("s1").agg(n=pl.len()),on="s1",how="left").with_columns(pl.col("t").fill_null(0),pl.col("n").fill_null(0))
         .with_columns(f=pl.when(pl.col("card")==0).then(1.0).otherwise(1.25*pl.col("t")/(1.25*pl.col("t")+0.25*(pl.col("card")-pl.col("t"))))))
    r={"variant":label}
    for c in W:
        r[f"cand_{c}"]=per.filter(pl.col("country")==c)["n"].mean(); r[f"oracle_{c}"]=per.filter(pl.col("country")==c)["f"].mean()
        r[f"recall_{c}"]=hit.filter(pl.col("country")==c)["found"].mean()*100
    r["cand"]=sum(W[c]*r[f"cand_{c}"] for c in W); r["oracle"]=sum(W[c]*r[f"oracle_{c}"] for c in W); r["recall"]=sum(W[c]*r[f"recall_{c}"] for c in W)
    hi=hit.filter(pl.col("country")=="India"); r["IN_native"]=hi.filter(pl.col("native"))["found"].mean()*100; r["IN_latin"]=hi.filter(~pl.col("native"))["found"].mean()*100
    return r
rows=[ev("B0 raw name + raw addr",{"name_raw":10,"addr_raw":10}),
      ev("B1 norm name + norm addr",{"name_norm":10,"addr_norm":10}),
      ev("norm name + raw addr",{"name_norm":10,"addr_raw":10}),
      ev("raw name + norm addr",{"name_raw":10,"addr_norm":10}),
      ev("translit name + raw addr",{"name_translit":10,"addr_raw":10}),
      ev("translit name + translit addr (V1b)",{"name_translit":10,"addr_translit":10}),
      ev("norm name + raw addr + native-skel k1",{"name_norm":10,"addr_raw":10,"name_skel_native":1}),
      ev("norm name + raw addr + native-skel k3",{"name_norm":10,"addr_raw":10,"name_skel_native":3}),
      ev("translit name + raw addr + native-skel k3",{"name_translit":10,"addr_raw":10,"name_skel_native":3}),
      ev("B0 raw + native-skel k3",{"name_raw":10,"addr_raw":10,"name_skel_native":3}),
      ev("B0 raw K11 (control)",{"name_raw":11,"addr_raw":11}),
      ev("B0 raw K12 (control)",{"name_raw":12,"addr_raw":12}),
      ev("raw+norm addr both K10, norm name K10",{"name_norm":10,"addr_raw":10,"addr_norm":10}),
]
pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(300); pl.Config.set_tbl_rows(40)
T=pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(4))
print(T.select("variant","cand","oracle","recall","cand_US","oracle_US","cand_India","oracle_India","IN_native","IN_latin"))
T.write_csv(f"{ART}/combos.csv")
