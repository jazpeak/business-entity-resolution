"""Train frozen-766-tree M001 LightGBM models and score only each held S1 fold."""
import hashlib, os, sys, time
import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = "/path/to/Entity"
M1 = f"{ROOT}/experiments/m001_pipeline/artifacts"
OUT = "artifacts"
os.makedirs(OUT, exist_ok=True)
FEATURES = lgb.Booster(model_file=f"{M1}/lgbm_m001.txt").feature_name()
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=255, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=48, verbose=-1, seed=0)
FOLDS = ["A0", "A1a", "A1b"]
t0 = time.time()

parts=[]
for country in ["US", "India"]:
    p=pl.read_parquet(f"{M1}/pairs__{country}.parquet",columns=["s1","a","label","part"]+FEATURES)
    parts.append(p.filter(pl.col("part")=="holdoutA").with_columns(country=pl.lit(country)))
P=pl.concat(parts).with_columns(fold=pl.col("s1").map_elements(
    lambda x:FOLDS[int(hashlib.sha1(x.encode()).hexdigest()[16:24],16)%3],return_dtype=pl.Utf8))
X=P.select(FEATURES).to_numpy().astype(np.float32); y=P["label"].to_numpy(); fold=P["fold"].to_numpy()
pred=np.full(P.height,np.nan,np.float32)
for held in FOLDS:
    tr,va=fold!=held,fold==held
    train_s1=set(P.filter(pl.Series(tr))["s1"].unique().to_list())
    valid_s1=set(P.filter(pl.Series(va))["s1"].unique().to_list())
    assert train_s1.isdisjoint(valid_s1)
    assert tr.sum()+va.sum()==P.height and not np.any(tr & va)
    print(held,"train",int(tr.sum()),"valid",int(va.sum()),"s1",len(train_s1),len(valid_s1),flush=True)
    model=lgb.train(PARAMS,lgb.Dataset(X[tr],y[tr],feature_name=FEATURES),num_boost_round=766)
    model.save_model(f"{OUT}/lgbm_oof3_train_not_{held}.txt")
    pred[va]=model.predict(X[va],num_iteration=766).astype(np.float32)
    print(held,"done",round(time.time()-t0,1),flush=True)
assert np.isfinite(pred).all()
old=pl.read_parquet(f"{M1}/scored_pairs.parquet",columns=["s1","a","p"]).rename({"p":"p_old_oof2"})
final=lgb.Booster(model_file=f"{M1}/lgbm_m001.txt")
pin=final.predict(X,num_iteration=766).astype(np.float32)
R=P.select("s1","a","label","country","fold").with_columns(
    p_new_oof3=pl.Series(pred),p_old_final_in_sample=pl.Series(pin)).join(old,on=["s1","a"],how="left",validate="1:1")
assert R["p_old_oof2"].null_count()==0
R.write_parquet(f"{OUT}/oof3_probabilities.parquet")
print("wrote",R.height,"rows",round(time.time()-t0,1),flush=True)
