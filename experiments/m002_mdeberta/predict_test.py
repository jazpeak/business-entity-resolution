"""Frozen M002 fusion, decoding, diagnostics, and submission writing."""
import os, subprocess, sys
import lightgbm as lgb
import numpy as np
import polars as pl
sys.path.insert(0,"/path/to/Entity/experiments/common")
from erdata import rd

TEST="/path/to/Entity/student_resource/dataset/test"; OUT="../../submissions/m002/output"
os.makedirs(OUT,exist_ok=True); F=["p","ce_logit","ce_prob","ce_rank","p_x_ce","p_minus_ce"]
fusion=lgb.Booster(model_file="artifacts/lgbm_fusion_A1a.txt"); parts=[]
for country in ["France","India","US"]:
    B=pl.read_parquet(f"artifacts_test/base__{country}.parquet")
    C=pl.read_parquet(f"artifacts_test/ce_candidates__{country}.parquet",columns=["s1","a","ce_rank"])
    C=C.join(pl.read_parquet(f"artifacts_test/ce_scores__{country}.parquet"),on=["s1","a"]).join(B,on=["s1","a"])
    C=C.with_columns(ce_prob=1/(1+(-pl.col("ce_logit")).exp()),p_x_ce=pl.col("p")/(1+(-pl.col("ce_logit")).exp()),p_minus_ce=pl.col("p")-1/(1+(-pl.col("ce_logit")).exp()))
    C=C.with_columns(pf=pl.Series(fusion.predict(C.select(F).to_numpy().astype(np.float32))))
    parts.append(B.join(C.select("s1","a","pf"),on=["s1","a"],how="left").with_columns(pl.col("pf").fill_null(pl.col("p")),country=pl.lit(country)))
S=pl.concat(parts); X=S.with_columns(r=pl.col("pf").rank("ordinal",descending=True).over("a")); best=X.filter(pl.col("r")==1)
best=(best.join(X.filter(pl.col("r")==2).select("a",p2="pf"),on="a",how="left").with_columns(pl.col("p2").fill_null(0.0))
      .filter((pl.col("pf")>=.5)&(pl.col("pf")-pl.col("p2")>=.4)))
s1=rd(f"{TEST}/test_source1.tsv")
lists=best.group_by("s1").agg(pl.col("a").sort().str.join(",").alias("matched_entity_ids"))
out=s1.select(pl.col("entity_id").alias("source1_entity_id"),"country").join(lists,left_on="source1_entity_id",right_on="s1",how="left").with_columns(pl.col("matched_entity_ids").fill_null(""))
out.select("source1_entity_id","matched_entity_ids").write_csv(f"{OUT}/matching_results.tsv",separator="\t",quote_style="never")
cands=S.group_by("s1").agg(pl.col("a").sort().str.join(",").alias("candidate_entity_ids"))
s1.select(pl.col("entity_id").alias("source1_entity_id")).join(cands,left_on="source1_entity_id",right_on="s1",how="left").with_columns(pl.col("candidate_entity_ids").fill_null("")).write_csv(f"{OUT}/candidate_pairs.tsv",separator="\t",quote_style="never")
stats=out.with_columns(k=pl.when(pl.col("matched_entity_ids")=="").then(0).otherwise(pl.col("matched_entity_ids").str.count_matches(",")+1)).group_by("country").agg(s1=pl.len(),pred_per_s1=pl.col("k").mean(),pred_empty_pct=(pl.col("k")==0).mean()*100).sort("country")
stats.write_csv("artifacts_test/country_diagnostics.csv"); print(stats)
r=subprocess.run([sys.executable,"/path/to/Entity/student_resource/utils/validate_submission.py","--matching",f"{OUT}/matching_results.tsv","--candidate",f"{OUT}/candidate_pairs.tsv","--test-dir",TEST,"--check-ids"],capture_output=True,text=True); print(r.stdout,r.stderr); raise SystemExit(r.returncode)
