"""Mandatory M003 probability audit. Read-only outside experiments/m003_k8/artifacts."""
import json, os, sys
import numpy as np
import polars as pl
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT="/path/to/Entity"; OUT="artifacts"; M1=f"{ROOT}/experiments/m001_pipeline/artifacts"
P=pl.read_parquet(f"{OUT}/oof3_probabilities.parquet")
VERSIONS=["p_new_oof3","p_old_oof2","p_old_final_in_sample"]
Q=[.001,.01,.05,.10,.25,.50,.75,.90,.95,.99,.999]

# Distribution and quality metrics by fold/country/label, plus fold-level all-label metrics.
rows=[]
groups=[]
for fold in ["A0","A1a","A1b"]:
  groups.append((fold,"ALL","all",P.filter(pl.col("fold")==fold)))
  for country in ["US","India"]:
    x=P.filter((pl.col("fold")==fold)&(pl.col("country")==country))
    groups.append((fold,country,"all",x))
    groups.append((fold,country,"negative",x.filter(pl.col("label")==0)))
    groups.append((fold,country,"positive",x.filter(pl.col("label")==1)))
for fold,country,label_group,x in groups:
  y=x["label"].to_numpy(); mixed=np.unique(y).size==2
  for v in VERSIONS:
    z=x[v].to_numpy()
    r={"fold":fold,"country":country,"label_group":label_group,"version":v,"count":len(z),
       "mean":float(z.mean()),"std":float(z.std()),"frac_gt_0.5":float((z>.5).mean()),"frac_gt_0.6":float((z>.6).mean()),
       "log_loss":float(log_loss(y,z,labels=[0,1])) if mixed else None,
       "roc_auc":float(roc_auc_score(y,z)) if mixed else None,
       "average_precision":float(average_precision_score(y,z)) if mixed else None}
    r.update({f"q{q:g}":float(np.quantile(z,q)) for q in Q}); rows.append(r)
stats=pl.DataFrame(rows); stats.write_csv(f"{OUT}/selfcheck_distributions.csv")

def paired_row(x,a,b,scope,fold,country,label_group):
  u,v=x[a].to_numpy(),x[b].to_numpy(); d=np.abs(u-v)
  return {"scope":scope,"fold":fold,"country":country,"label_group":label_group,"a":a,"b":b,"count":len(d),
          "mean_signed_diff":float((u-v).mean()),"mad":float(d.mean()),"median_abs_diff":float(np.median(d)),
          "p95_abs_diff":float(np.quantile(d,.95)),"p99_abs_diff":float(np.quantile(d,.99)),"max_abs_diff":float(d.max()),
          "pearson":float(pearsonr(u,v).statistic),"spearman":float(spearmanr(u,v).statistic),
          "frac_abs_gt_0.01":float((d>.01).mean()),"frac_abs_gt_0.05":float((d>.05).mean()),"frac_abs_gt_0.10":float((d>.10).mean())}
paired=[]
comparators=["p_old_oof2","p_old_final_in_sample"]
for b in comparators:
  paired.append(paired_row(P,"p_new_oof3",b,"all","ALL","ALL","all"))
  for fold in ["A0","A1a","A1b"]:
    x=P.filter(pl.col("fold")==fold); paired.append(paired_row(x,"p_new_oof3",b,"fold",fold,"ALL","all"))
    for country in ["US","India"]:
      c=x.filter(pl.col("country")==country)
      paired.append(paired_row(c,"p_new_oof3",b,"fold_country",fold,country,"all"))
      for label,label_name in [(0,"negative"),(1,"positive")]:
        paired.append(paired_row(c.filter(pl.col("label")==label),"p_new_oof3",b,"fold_country_label",fold,country,label_name))
paired=pl.DataFrame(paired); paired.write_csv(f"{OUT}/selfcheck_paired.csv")

# Threshold crossing directions.
cross=[]
for b in comparators:
  for fold in ["A0","A1a","A1b"]:
    for country in ["US","India"]:
      x=P.filter((pl.col("fold")==fold)&(pl.col("country")==country)); n=x.height
      for t in [.5,.6]:
        cross.append({"comparator":b,"fold":fold,"country":country,"threshold":t,"count":n,
          "old_below_new_above":x.filter((pl.col(b)<=t)&(pl.col("p_new_oof3")>t)).height/n,
          "old_above_new_below":x.filter((pl.col(b)>t)&(pl.col("p_new_oof3")<=t)).height/n})
pl.DataFrame(cross).write_csv(f"{OUT}/selfcheck_threshold_crossings.csv")

# Top-K membership churn within each S1.
ranks=P
for v in VERSIONS:
  ranks=ranks.with_columns(pl.col(v).rank("ordinal",descending=True).over("s1").alias(f"rank_{v}"))
churn=[]
for b in comparators:
  for fold in ["A0","A1a","A1b"]:
    for country in ["US","India"]:
      x=ranks.filter((pl.col("fold")==fold)&(pl.col("country")==country))
      for k in [5,8]:
        a=f"rank_p_new_oof3"; q=f"rank_{b}"
        pair=x.with_columns(changed=((pl.col(a)<=k)!=(pl.col(q)<=k))).group_by("s1").agg(
          changed_rows=pl.col("changed").sum(),same=(pl.col("changed").sum()==0))
        churn.append({"comparator":b,"fold":fold,"country":country,"k":k,"s1":pair.height,
          "s1_any_membership_change":1-pair["same"].mean(),"mean_symmetric_diff_rows":pair["changed_rows"].mean(),
          "row_membership_change":x.filter((pl.col(a)<=k)!=(pl.col(q)<=k)).height/x.height})
pl.DataFrame(churn).write_csv(f"{OUT}/selfcheck_topk_churn.csv")

# Full candidate-graph owner and margin comparison. Non-holdoutA scores remain unchanged.
S=pl.read_parquet(f"{M1}/scored_pairs.parquet",columns=["s1","a","p"]).rename({"p":"base_p"})
S=S.join(P.select("s1","a",*VERSIONS),on=["s1","a"],how="left")
for v in VERSIONS: S=S.with_columns(pl.col(v).fill_null(pl.col("base_p")))
winner={}
for v in VERSIONS:
  x=S.with_columns(r=pl.col(v).rank("ordinal",descending=True).over("a"))
  first=x.filter(pl.col("r")==1).select("a",pl.col("s1").alias(f"owner_{v}"),pl.col(v).alias(f"p1_{v}"))
  second=x.filter(pl.col("r")==2).select("a",pl.col(v).alias(f"p2_{v}"))
  winner[v]=first.join(second,on="a",how="left").with_columns(pl.col(f"p2_{v}").fill_null(0.0)).with_columns(
      (pl.col(f"p1_{v}")-pl.col(f"p2_{v}")).alias(f"margin_{v}"))
W=winner["p_new_oof3"]
for v in comparators: W=W.join(winner[v],on="a")
owner=[]
for b in comparators:
  dm=(W[f"margin_p_new_oof3"]-W[f"margin_{b}"]).abs()
  r={"comparator":b,"aux":W.height,"owner_change":float((W[f"owner_p_new_oof3"]!=W[f"owner_{b}"]).mean()),
     "margin_mad":float(dm.mean()),"margin_p95_abs_diff":float(dm.quantile(.95)),"margin_p99_abs_diff":float(dm.quantile(.99))}
  for t in [.3,.4]: r[f"margin_cross_{t}"]=float(((W[f"margin_p_new_oof3"]>t)!=(W[f"margin_{b}"]>t)).mean())
  for tau,delta,name in [(.6,.3,"m001"),(.5,.4,"m002")]:
    an=(W[f"p1_p_new_oof3"]>=tau)&(W[f"margin_p_new_oof3"]>=delta)
    ab=(W[f"p1_{b}"]>=tau)&(W[f"margin_{b}"]>=delta)
    r[f"accept_change_{name}"]=float((an!=ab).mean())
  owner.append(r)
pl.DataFrame(owner).write_csv(f"{OUT}/selfcheck_owner_margin.csv")

# Explicit stop flags versus old OOF2.
all_new=stats.filter((pl.col("country")=="ALL")&(pl.col("label_group")=="all")&(pl.col("version")=="p_new_oof3"))
all_old=stats.filter((pl.col("country")=="ALL")&(pl.col("label_group")=="all")&(pl.col("version")=="p_old_oof2"))
mean_shift=max(abs(a-b) for a,b in zip(all_new["mean"],all_old["mean"]))
logloss_worsen=max(a-b for a,b in zip(all_new["log_loss"],all_old["log_loss"]))
neg=stats.filter((pl.col("label_group")=="negative")&pl.col("country").is_in(["US","India"]))
new_neg=neg.filter(pl.col("version")=="p_new_oof3").sort(["fold","country"])
old_neg=neg.filter(pl.col("version")=="p_old_oof2").sort(["fold","country"])
neg_q99_increase=max(a-b for a,b in zip(new_neg["q0.99"],old_neg["q0.99"]))
country_delta=[]
for fold in ["A0","A1a","A1b"]:
  d=[]
  for c in ["US","India"]:
    z=stats.filter((pl.col("fold")==fold)&(pl.col("country")==c)&(pl.col("label_group")=="all"))
    d.append(z.filter(pl.col("version")=="p_new_oof3")["mean"][0]-z.filter(pl.col("version")=="p_old_oof2")["mean"][0])
  country_delta.append(abs(d[0]-d[1]))
owner_df=pl.DataFrame(owner); owner_churn=owner_df.filter(pl.col("comparator")=="p_old_oof2")["owner_change"][0]
flags={"large_mean_shift":mean_shift>.01,"logloss_worsening":logloss_worsen>.005,
       "country_specific_movement":max(country_delta)>.005,"negative_tail_inflation":neg_q99_increase>.03,
       "major_owner_churn":owner_churn>.01,"values":{"max_mean_shift":mean_shift,"max_logloss_worsen":logloss_worsen,
       "max_country_delta_difference":max(country_delta),"max_negative_q99_increase":neg_q99_increase,"owner_churn":owner_churn}}
with open(f"{OUT}/selfcheck_flags.json","w") as f: json.dump(flags,f,indent=2)
print("PAIRED ALL",paired.filter(pl.col("scope")=="all"))
print("OWNER",owner_df)
print("FLAGS",json.dumps(flags,indent=2))
