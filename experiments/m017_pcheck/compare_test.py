"""M017 part 2: apply fusion variants A/B/C (fusion/fusion_{0,1,2}.json) to the cached M015 test features and compare the decoded
predictions by country. If dropping M001 p changes France much more than US/India, p carries something France-specific."""
import json, sys
import numpy as np
import polars as pl
import xgboost as xgb
sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import rd  # noqa: E402
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220)

T = "/path/to/Entity/student_resource/dataset/test"
D = pl.read_parquet("artifacts/test_features_m015.parquet")
base = pl.concat([pl.read_parquet(f"/path/to/Entity/experiments/m002_mdeberta/artifacts_test/base__{c}.parquet") for c in ["France", "India", "US"]])
ctry = rd(f"{T}/test_source1.tsv").select(s1="entity_id", country="country")
names = {0: "A as submitted", 1: "B no p-products", 2: "C no M001 p"}
pred = {}
for k, name in names.items():
    mf = json.load(open(f"fusion/fusion_{k}_meta.json")); bst = xgb.Booster(); bst.load_model(f"fusion/fusion_{k}.json"); bst.set_param({"device": "cpu"})
    fused = D.select("s1", "a").with_columns(pf=pl.Series(bst.inplace_predict(D.select(mf["features"]).to_numpy().astype(np.float32))))
    S = base.join(fused, on=["s1", "a"], how="left").with_columns(pl.col("pf").fill_null(pl.col("p")))
    X = S.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
    best = (X.filter(pl.col("r") == 1).join(X.filter(pl.col("r") == 2).select("a", p2="pf"), on="a", how="left").with_columns(pl.col("p2").fill_null(0.0))
              .filter((pl.col("pf") >= mf["tau"]) & (pl.col("pf") - pl.col("p2") >= mf["delta"])))
    pred[k] = best.select("s1", "a").join(ctry, on="s1")
    print(f"{name}: tau {mf['tau']} delta {mf['delta']} | holdoutB {mf['holdoutB_f05']:.5f} | test matches {best.height:,}")
A = pred[0]
rows = []
for k in (1, 2):
    V = pred[k]
    for c in ["France", "India", "US"]:
        a, v = A.filter(pl.col("country") == c), V.filter(pl.col("country") == c)
        both = a.join(v, on=["s1", "a"], how="semi").height
        only_a, only_v = a.height - both, v.height - both
        own = a.join(v.select("a", s1v="s1"), on="a").filter(pl.col("s1") != pl.col("s1v")).height
        n_s1 = ctry.filter(pl.col("country") == c).height
        rows.append({"variant vs A": names[k], "country": c, "A matches": a.height, "variant matches": v.height,
                     "only in A": only_a, "only in variant": only_v, "owner changed": own,
                     "changed per 1k S1": round((only_a + only_v) / n_s1 * 1000, 2), "disagreement %": round((only_a + only_v) / max(a.height, 1) * 100, 3)})
print(pl.DataFrame(rows))
